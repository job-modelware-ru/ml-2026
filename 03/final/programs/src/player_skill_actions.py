"""Build player shot profiles using linked Understat and Transfermarkt fixtures."""
import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from dynamic_player_filter import appearance_history
from import_lineups import CACHE
from player_market import load_rosters
from player_skill_dimensions import OUT
from player_strength_profiles import profiles
from prepare_rating_shots import LEAGUES, prepare
from replacement_stints import ALIASES


def normalize(name):
    value = unicodedata.normalize("NFKD",str(name)).casefold()
    return tuple(re.findall(r"[a-z0-9]+","".join(c for c in value if not unicodedata.combining(c))))


def resolver(roster):
    names = {p:normalize(n) for p,n in zip(roster.player_id,roster.player_name)}
    def resolve(name):
        if pd.isna(name):
            return None
        tokens = normalize(name)
        matches = [p for p,x in names.items() if x==tokens]
        if not matches and len(tokens)>=2:
            matches = [p for p,x in names.items() if tokens and set(tokens)<=set(x)]
        return matches[0] if len(matches)==1 else None
    return resolve


def main(*, write_history=False, fixtures=None, appearances=None):
    fx,xi = load_rosters() if fixtures is None else fixtures
    apps = appearance_history(fx) if appearances is None else appearances
    names = pd.read_csv(CACHE/"appearances.csv.gz",usecols=["game_id","player_id","player_name"])
    apps = apps.merge(names,on=["game_id","player_id"],validate="1:1")
    apps = apps[apps.minutes_played>0]
    groups = dict(tuple(apps.groupby(["game_id","player_club_id"])))
    f = fx.assign(year=fx.season.str[:4].astype(int)).set_index(["league","year","home","away"])
    accum = defaultdict(lambda:np.zeros(6))
    on_target = []
    audit = []
    history = []
    for league,source in LEAGUES.items():
        path = CACHE/f"{league}_skill_shots.csv.gz"
        if not path.exists():
            prepare(league,source,skills=True)
        shots = pd.read_csv(path)
        for (year,h,a),batch in shots.groupby(["season","home_team","away_team"]):
            key = league,int(year),ALIASES.get(h,h),ALIASES.get(a,a)
            if key not in f.index:
                continue
            r = f.loc[key]
            if (r.home_goals,r.away_goals)!=(batch.home_goals.iloc[0],batch.away_goals.iloc[0]):
                continue
            club_groups = [groups.get((r.game_id,c)) for c in [r.home_club_id,r.away_club_id]]
            if any(g is None or g.minutes_played.sum()<900 for g in club_groups):
                continue
            game_stats = defaultdict(lambda:np.zeros(6))
            find = [resolver(g) for g in club_groups]
            keepers = []
            for side,g in enumerate(club_groups):
                club = [r.home_club_id,r.away_club_id][side]
                ks = g[g.position.eq("Goalkeeper")]
                keepers.append(ks.player_id.iloc[0] if len(ks)==1 and ks.minutes_played.iloc[0]>=90
                               and ks.player_id.iloc[0] in xi.get((r.game_id,club),()) else None)
                for person in g.itertuples():
                    game_stats[person.player_id][0] += min(90,person.minutes_played)
            n_shots=n_linked=n_assists=n_assists_linked=0
            for shot in batch.itertuples():
                if shot.result=="OwnGoal" or shot.situation=="Penalty":
                    continue
                side = 0 if shot.venue=="h" else 1
                shooter = find[side](shot.player)
                assist = find[side](shot.player_assisted)
                goal = shot.result=="Goal"
                n_shots += 1
                n_linked += shooter is not None
                n_assists += pd.notna(shot.player_assisted)
                n_assists_linked += assist is not None
                if shooter is not None:
                    game_stats[shooter][1:4] += [1,shot.xG,goal]
                if assist is not None:
                    game_stats[assist][4:6] += [shot.xG,1]
                if shot.result in {"SavedShot","Goal"}:
                    on_target.append(dict(year=int(year),keeper=keepers[1-side],goal=int(goal),xg=shot.xG))
            for player_id, stats in game_stats.items():
                accum[player_id] += stats
                if write_history:
                    history.append((r.date,player_id,*stats))
            audit.append(dict(league=league,date=r.date,game_id=r.game_id,shots=n_shots,linked=n_linked,
                              assisted=n_assists,assister_linked=n_assists_linked))
    if write_history:
        return pd.DataFrame(history,columns=["date","player_id","covered_minutes","shots","shot_xg","shot_goals","assisted_xg","created_shots"])
    audit = pd.DataFrame(audit)
    audit.to_csv(OUT/"action_coverage.csv",index=False)
    print(audit.groupby("league")[["shots","linked","assisted","assister_linked"]].sum())
    target = pd.DataFrame(on_target)
    x = logit(target[["xg"]].clip(.0001,.9999))
    estimates = []
    for year in sorted(target.year.unique())[1:]:
        tr = target.year<year
        te = (target.year==year)&target.keeper.notna()
        model = LogisticRegression().fit(x[tr],target.goal[tr])
        frame = target.loc[te,["keeper","goal"]].assign(expected=model.predict_proba(x[te])[:,1])
        estimates.append(frame)
    saves = pd.concat(estimates).groupby("keeper").agg(keeper_shots=("goal","size"),
                                                      conceded=("goal","sum"),expected=("expected","sum"))
    saves["keeper_prevented_per100"] = (saves.expected-saves.conceded)*100/(saves.keeper_shots+50)
    shots = pd.DataFrame.from_dict(accum,orient="index",
        columns=["shot_sample_minutes","shots","shot_xg","goals","assisted_xg","created_shots"])
    shots["creation_per90"] = 90*shots.assisted_xg/(shots.shot_sample_minutes+450)
    shots["finishing_per100"] = 100*(shots.goals-shots.shot_xg)/(shots.shots+50)
    shots.loc[shots.shots==0,"finishing_per100"] = np.nan
    summary = pd.read_csv(OUT/"attack_defense.csv")
    meta = pd.read_csv(CACHE/"dynamic_players.csv.gz",usecols=["player_id","name"])
    summary = summary.merge(meta,on="player_id",how="left",validate="1:1")
    external = profiles()[["player_id","xt90","action_minutes"]]
    summary = summary.merge(external,on="player_id",how="left",validate="1:1")
    summary = summary.join(shots,on="player_id").join(saves,on="player_id")
    summary.to_csv(OUT/"profiles.csv",index=False)
    print("Profiles",len(summary),summary[["attack","defense","xt90","creation_per90","finishing_per100",
                                          "keeper_prevented_per100"]].count().to_dict())


if __name__=="__main__":
    main()

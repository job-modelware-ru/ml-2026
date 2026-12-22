"""Compare the previous match-minute player rating with stint ratings at one cutoff."""
import numpy as np
import pandas as pd

from availability_projection import load_minutes
from dated_squad import role_group
from import_lineups import CACHE, KEYS, ROOT
from player_market import design_row, fit, load_rosters
from replacement_stints import OUT, fit_data, fit_stint_ratings


def main():
    fx, xi = load_rosters()
    cutoff = fx.date.max() + pd.Timedelta(days=1)
    minutes = load_minutes(fx)
    vocab, matrix, dates, values, _ = fit_data(fx, xi)
    ratings = fit_stint_ratings(vocab, matrix, dates, values, cutoff)
    played = np.asarray(abs(matrix).T @ (90 * values[:, 0])).ravel()
    measured = {int(k[7:]):m for k,m in zip(vocab.get_feature_names_out(), played) if k.startswith("player_")}

    xg = pd.read_csv(ROOT/"data/enriched_matches.csv", parse_dates=["date"])
    fx = fx.merge(xg[KEYS+["home_xg","away_xg"]],on=KEYS,validate="1:1")
    rows, targets, match_dates = [], [], []
    for r in fx.itertuples():
        h, a = r.home_club_id, r.away_club_id
        clubs = [h,a]
        apps = [minutes.get((r.game_id,c),{}) for c in clubs]
        if any(len(xi.get((r.game_id,c),()))!=11 or sum(m.values())<900 for c,m in zip(clubs,apps)):
            continue
        hp, ap = [{p:min(m,90)/990 for p,m in side.items() if m>0} for side in apps]
        rows.extend([design_row(r.league,h,a,hp,ap,True),design_row(r.league,a,h,ap,hp,False)])
        targets.extend(np.log1p([r.home_xg,r.away_xg]))
        match_dates.extend([r.date,r.date])
    (old_vocab,coef),_ = fit(rows,np.array(targets),match_dates,cutoff,.5,730)
    old = dict(zip(old_vocab.get_feature_names_out(), coef))
    meta = pd.read_csv(CACHE/"game_lineups.csv.gz",usecols=["game_id","club_id","player_id","player_name","position","type"])
    meta = meta[meta.type.eq("starting_lineup") | meta.type.eq("substitutes")]
    sides = pd.concat([fx[["game_id","date",s+"_club_id",s]].set_axis(["game_id","date","club_id","club"],axis=1)
                       for s in ["home","away"]])
    meta = meta.merge(sides,on=["game_id","club_id"],validate="m:1")
    meta = meta.dropna(subset=["position"]).sort_values("date").drop_duplicates("player_id",keep="last").set_index("player_id")
    table = []
    for p,(goal,expected) in ratings.items():
        attack, vulnerability = old.get(f"player_attack:{p}"), old.get(f"player_vulnerability:{p}")
        info = meta.loc[p] if p in meta.index else None
        table.append(dict(player_id=p,name=info.player_name if info is not None else "",last_club=info.club if info is not None else "",
                          position=info.position if info is not None else "",minutes=measured[p],
                          old_net=(attack-vulnerability)/11 if attack is not None and vulnerability is not None else np.nan,
                          goal_rapm=goal,xg_rapm=expected,new_net=(goal+expected)/2))
    df = pd.DataFrame(table)
    df["role"] = df.position.map(lambda p: role_group(p) if p else "")
    eligible = df.minutes.ge(900) & df.old_net.notna() & df.role.ne("")
    for field in ["old_net","new_net"]:
        df.loc[eligible,field+"_rank"] = df[eligible].groupby("role")[field].rank(ascending=False,method="min")
    df["rank_gain"] = df.old_net_rank-df.new_net_rank
    df["as_of"] = cutoff.date()
    df.sort_values(["role","new_net_rank","player_id"]).to_csv(OUT/"player_ratings.csv",index=False)
    print(cutoff,len(df),eligible.sum(),df.name.eq("").sum(),df[eligible].groupby("role").size())
    print(df[df.name.str.contains("Kane|Rodri$|ter Stegen|Lewandowski")][["name","role","old_net_rank","new_net_rank","goal_rapm","xg_rapm"]].to_string(index=False))


if __name__=="__main__":
    main()

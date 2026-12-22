"""Compare past-only goal and xG RAPM estimates for projected replacements."""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from availability_projection import load_minutes
from import_lineups import CACHE, KEYS, ROOT, digest
from market_residual import interval
from player_market import load_rosters
from table_stakes import CLASSES, MARKET

OUT = ROOT / "results/replacement_stints"
ALIASES = dict(line.split("|") for line in """Ipswich|Ipswich Town
Leeds|Leeds United
Leicester|Leicester City
Luton|Luton Town
Manchester United|Manchester Utd
Newcastle United|Newcastle Utd
Norwich|Norwich City
Nottingham Forest|Nott'ham Forest
Sheffield United|Sheffield Utd
West Bromwich Albion|West Brom
Wolverhampton Wanderers|Wolves
Arminia Bielefeld|Arminia
Bayer Leverkusen|Leverkusen
Borussia Dortmund|Dortmund
Borussia M.Gladbach|Gladbach
Darmstadt|Darmstadt 98
Eintracht Frankfurt|Eint Frankfurt
FC Cologne|Köln
FC Heidenheim|Heidenheim
Fortuna Duesseldorf|Düsseldorf
Greuther Fuerth|Greuther Fürth
Hertha Berlin|Hertha BSC
Paderborn|Paderborn 07
RasenBallsport Leipzig|RB Leipzig
VfB Stuttgart|Stuttgart
Alaves|Alavés
Almeria|Almería
Atletico Madrid|Atlético Madrid
Cadiz|Cádiz
Leganes|Leganés
Real Betis|Betis
Real Valladolid|Valladolid
SD Huesca|Huesca""".splitlines())


def shot_groups(fixtures, *, shot_directory=CACHE):
    groups = {}
    for league in fixtures.league.unique():
        shots = pd.read_csv(shot_directory / f"{league}_minute_shots.csv.gz")
        assert shots.id.is_unique and shots.venue.isin(["h","a"]).all()
        assert shots.xG.between(0,1).all() and shots.minute.ge(0).all()
        for (year,h,a), g in shots.groupby(["season","home_team","away_team"]):
            key = league, int(year), ALIASES.get(h,h), ALIASES.get(a,a)
            # Understat minutes start at zero. Put a shot inside its minute.
            times = g.minute.to_numpy()+0.5
            values = np.where(g.venue=="h",g.xG,-g.xG)
            groups[key] = times,values,(g.home_goals.iloc[0],g.away_goals.iloc[0])
    return groups


def reconstruct(r, xi, events, shots, *, separate=False, include_dismissals=False):
    if shots is None or shots[2] != (r.home_goals,r.away_goals):
        return [], "missing_or_unmatched_shots"
    clubs = [r.home_club_id,r.away_club_id]
    squads = [set(xi.get((r.game_id,c),())) for c in clubs]
    if any(len(s)!=11 for s in squads) or squads[0]&squads[1]:
        return [], "invalid_xi"
    goals = []
    changes = defaultdict(list)
    dismissals = defaultdict(set)
    removed = set()
    for e in events:
        if e.club_id not in clubs or not np.isfinite(e.minute):
            return [], "invalid_event"
        side = clubs.index(e.club_id)
        if e.type=="Cards" and any(w in str(e.description).lower() for w in ["red card","second yellow"]):
            if not include_dismissals:
                return [], "dismissal"
            if pd.isna(e.player_id):
                return [], "invalid_dismissal"
            dismissals[max(0,int(e.minute))].add((side,int(e.player_id)))
        if e.type=="Substitutions":
            if pd.isna(e.player_in_id) or pd.isna(e.player_id):
                return [], "invalid_substitution"
            changes[max(0,int(e.minute))].append((side,int(e.player_id),int(e.player_in_id)))
        if e.type=="Goals":
            goals.append((max(0,e.minute-.5),side))
    if [sum(s==i for _,s in goals) for i in [0,1]] != [r.home_goals,r.away_goals]:
        return [], "goal_mismatch"
    shot_time, shot_value, _ = shots
    end = max(90, np.ceil(max(shot_time)), max(changes,default=0), max(dismissals,default=0),
              np.ceil(max((t for t,_ in goals),default=0)))
    start = 0
    records = []
    for stop in sorted(set(changes) | set(dismissals) | {end}):
        if stop > start:
            row = {f"player_{p}":sign for sign,s in zip([1.,-1.],squads) for p in s}
            row.update({f"club_{clubs[0]}":np.sqrt(10), f"club_{clubs[1]}":-np.sqrt(10),
                        f"venue_{r.league}":10.})
            if include_dismissals and len(squads[0])!=len(squads[1]):
                row[f"manpower_{r.league}"] = len(squads[0])-len(squads[1])
            by_side = [sum(start<=t<stop and s==i for t,s in goals) for i in [0,1]]
            segment_shots = shot_value[(shot_time>=start)&(shot_time<stop)]
            duration = (stop-start)/90
            if separate:
                home_xg = segment_shots[segment_shots>0].sum()
                away_xg = -segment_shots[segment_shots<0].sum()
                records.append((row,duration,*by_side,home_xg,away_xg))
            else:
                records.append((row,duration,by_side[0]-by_side[1],segment_shots.sum()))
        substitutions = changes[stop]
        cards = dismissals[stop]
        involved = {(side,p) for side,old,new in substitutions for p in (old,new)}
        if cards & involved:
            return [], "ambiguous_dismissal_minute"
        for side,player in sorted(cards):
            if player in squads[side]:
                squads[side].remove(player)
                removed.add(player)
            elif any(s==side and new==player for later,items in changes.items() if later>stop
                     for s,_,new in items):
                return [], "dismissed_before_entry"
        for side,old,new in substitutions:
            if old not in squads[side] or new in squads[0]|squads[1] or new in removed:
                return [], "invalid_substitution"
            squads[side].remove(old)
            squads[side].add(new)
        start = stop
    return records, "used"


def fit_data(fixtures, xi, *, separate=False, shot_directory=CACHE, include_dismissals=False):
    path = CACHE / "events_complete.gz"
    if digest(path)!="80eb3b2a85c780b2caaf1e8850c3d16de7f8b1240b53aaf415bdc56b641d7d68":
        raise ValueError("Unexpected event archive")
    frame = pd.read_csv(path)
    events = {k:list(g.itertuples()) for k,g in frame[frame.game_id.isin(fixtures.game_id)].groupby("game_id")}
    shots = shot_groups(fixtures,shot_directory=shot_directory)
    design, dates, values, coverage = [], [], [], []
    for r in fixtures.itertuples():
        key = r.league,int(r.season[:4]),r.home,r.away
        segments,status = reconstruct(r,xi,events.get(r.game_id,[]),shots.get(key),separate=separate,include_dismissals=include_dismissals)
        for row,duration,*outcomes in segments:
            design.append(row)
            dates.append(r.date)
            values.append([duration,*[outcome/duration for outcome in outcomes]])
        coverage.append(dict(game_id=r.game_id,date=r.date,league=r.league,status=status,stints=len(segments)))
    vocab = DictVectorizer()
    matrix = vocab.fit_transform(design)
    return vocab,matrix,pd.DatetimeIndex(dates),np.array(values),pd.DataFrame(coverage)


def fit_stint_ratings(vocab, matrix, dates, values, cutoff):
    mask = dates < cutoff
    duration, goals, xg = values[mask].T
    weights = duration*2**(-((cutoff-dates[mask]).days.to_numpy())/730)
    model = Ridge(alpha=40,solver="lsqr",fit_intercept=False,tol=1e-8)
    model.fit(matrix[mask],np.column_stack([goals,xg]),sample_weight=weights)
    return {int(k[7:]):v for k,v in zip(vocab.get_feature_names_out(),model.coef_.T) if k.startswith("player_")}


def exposure(minutes):
    total = sum(np.clip(v,0,90) for v in minutes.values())
    return {p:11*np.clip(v,0,90)/total for p,v in minutes.items()}


def shifted(p, diff):
    home = (1-p[1])*expit(np.log(p[2]/p[0])+diff)
    return np.array([1-p[1]-home,p[1],home])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fx,xi = load_rosters()
    minutes = load_minutes(fx)
    vocab,matrix,dates,values,coverage = fit_data(fx,xi)
    coverage.to_csv(OUT/"coverage.csv",index=False)
    archive = pd.read_csv(ROOT/"results/independent_binary_heads/predictions.csv",parse_dates=["date"])
    fx = fx.merge(archive[KEYS+MARKET+[f"{s}_{c}" for s in ["v12","v12_draw_joint_side"] for c in CLASSES]],
                  on=KEYS,how="left",validate="1:1")
    files = ROOT/"results/learned_squad"
    roster = pd.read_csv(files/"players.csv",parse_dates=["date"])
    names = roster.dropna(subset=["name"]).set_index(["date","team","name"]).player_id
    if not names.index.is_unique:
        raise ValueError("Ambiguous player name")
    swaps = pd.read_csv(files/"replacements.csv",parse_dates=["date"])
    pairs = defaultdict(list)
    for r in swaps.itertuples():
        k = r.date,r.team
        old = names.loc[k+(r.absent,)]
        new = 0 if r.replacement=="unknown" else names.loc[k+(r.replacement,)]
        pairs[k].append((old,new,r))
    for (date,team),moves in pairs.items():
        missing = roster[(roster.date==date)&(roster.team==team)&roster.out]
        for player in missing.itertuples():
            np.testing.assert_allclose(sum(r.minutes for old,_,r in moves if old==player.player_id),player.usual_minutes)
    usage = defaultdict(lambda:deque(maxlen=8))
    predictions, details = [], []
    for month,batch in fx.groupby(fx.date.dt.to_period("M"),sort=True):
        cutoff = month.start_time-pd.Timedelta(days=1)
        if batch[MARKET[0]].notna().any():
            rating = fit_stint_ratings(vocab, matrix, dates, values, cutoff)
        for r in batch.sort_values("date").itertuples():
            evaluate = pd.notna(getattr(r,MARKET[0]))
            net,gross,drift = np.zeros((3,2))
            has_news = False
            for sign,team,club in [(1,r.home,r.home_club_id),(-1,r.away,r.away_club_id)]:
                history = [s for date,s in usage[club] if date<r.date-pd.Timedelta(days=1)]
                if evaluate:
                    for old,new,move in pairs.get((r.date,team),[]):
                        has_news = True
                        lost = rating.get(old,np.zeros(2))
                        reserve = rating.get(new,np.zeros(2))
                        delta = (reserve-lost)*move.minutes/90
                        gross -= sign*lost*move.minutes/90
                        net += sign*delta
                        details.append(dict(date=r.date,team=team,absent=move.absent,replacement=move.replacement,
                                            minutes=move.minutes,goal_old=lost[0],goal_new=reserve[0],
                                            xg_old=lost[1],xg_new=reserve[1],goal_change=delta[0],xg_change=delta[1]))
                    if len(history)==8:
                        strength = np.array([sum((w*rating.get(p,np.zeros(2)) for p,w in s.items()),np.zeros(2)) for s in history])
                        drift += sign*(strength[-2:].mean(axis=0)-strength.mean(axis=0))
                actual = minutes.get((r.game_id,club),{})
                if len(actual)>=11 and sum(actual.values())>=900:
                    usage[club].append((r.date,exposure(actual)))
            if evaluate:
                base = np.array([getattr(r,"v12_draw_joint_side_"+c) for c in CLASSES])
                row = {k:getattr(r,k) for k in KEYS}
                row.update(news=has_news,outcome=int(1+np.sign(r.home_goals-r.away_goals)))
                models = dict(base=base,v12=[getattr(r,"v12_"+c) for c in CLASSES],market=[getattr(r,k) for k in MARKET])
                for name,delta in [("goal",net[0]),("xg",net[1]),("net",net.mean()),("gross",gross.mean()),("recent",drift.mean())]:
                    models[name] = shifted(base,delta) if delta else base
                for name,probs in models.items():
                    np.testing.assert_allclose(sum(probs),1)
                    assert min(probs)>0
                    row.update({name+"_"+c:v for c,v in zip(CLASSES,probs)})
                predictions.append(row)
    pred = pd.DataFrame(predictions)
    assert len(pred)==3198 and pred.news.sum()==8
    metrics = []
    for scope,g in [("all",pred),("news",pred[pred.news])]:
        def loss(name):
            p = g[[name+"_"+c for c in CLASSES]].to_numpy()
            return -np.log(p[np.arange(len(g)),g.outcome])
        for name in models:
            d = loss(name)-loss("base")
            lo,hi = interval(d,g.date.dt.to_period("W-SUN").astype(str).to_numpy())
            metrics.append(dict(scope=scope,model=name,n=len(g),log_loss=loss(name).mean(),delta_base=d.mean(),low=lo,high=hi))
    pd.DataFrame(details).to_csv(OUT/"pairs.csv",index=False)
    pred.to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(coverage.groupby("status").stints.agg(["size","sum"]))


if __name__=="__main__":
    main()

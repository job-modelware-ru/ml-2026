"""Replay a dated availability register and value role-aware minute replacements."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

from availability_projection import load_minutes
from player_market import load_rosters, design_row, fit, correct
from market_implied_goals import inverse_market
from import_lineups import CACHE, KEYS, ROOT
from table_stakes import BASE, CLASSES, MARKET

OUT = ROOT/"results/dated_squad"


def role_group(position):
    if position=="Goalkeeper":
        return "keeper"
    if "Back" in position or position in ("Defender","Sweeper"):
        return "defender"
    if "Midfield" in position or "midfield" in position.lower():
        return "midfield"
    return "attack"


def project(games,cutoff):
    """Empirical probability and unconditional minutes over recent squad selections."""
    recent = [item for item in games if item[0]<cutoff][-8:]
    if not recent:
        return {}
    weights = np.array([2**(-(cutoff-d).days/28) for d,_,_ in recent])
    weights /= weights.sum()
    result = defaultdict(lambda:np.zeros(3))
    for w,(_,minutes,xi) in zip(weights,recent):
        for pid,m in minutes.items():
            result[pid] += w*np.array([float(m>0),float(pid in xi),np.clip(m,0,90)])
    return dict(result)


def adjust(base,excluded,roles,games=()):
    after = {p:v.copy() for p,v in base.items()}
    recipients = []
    for p in excluded:
        if p in after:
            after[p][:] = 0
    for p in sorted(excluded & base.keys()):
        left = base[p][2]
        role = roles.get(p)
        if left<=0:
            continue
        candidates = [i for i in base if i not in excluded and roles.get(i) and role
                      and role_group(roles[i])==role_group(role)]
        # Prefer reserves who actually gained minutes when this player missed past games.
        previous = games[-24:]
        def priority(i):
            absent_games = [m for _,m,_ in previous if m.get(p,0)<20]
            prior = base[i][2]
            conditional = (3*prior+sum(min(90,m.get(i,0)) for m in absent_games))/(3+len(absent_games))
            return (roles[i]!=role,-(conditional-prior),-base[i][0]*(1-base[i][1]),i)
        candidates.sort(key=priority)
        for i in candidates:
            take = min(left,90-after[i][2])
            if take<=0:
                continue
            after[i][2] += take
            # Consistent bounds for appearance/start probabilities under extra minutes.
            after[i][0] = max(after[i][0],after[i][2]/90)
            after[i][1] = min(after[i][0],after[i][1]+base[p][1]*take/max(base[p][2],1e-12))
            recipients.append((p,i,take))
            left -= take
            if left<1e-8:
                break
        if left>1e-8:
            recipients.append((p,0,left))  # Unidentified replacement, neutral player effect.
    return after,recipients


def run(news_path,out,learned=False):
    if learned:
        import json
        from learned_replacements import OUT as trained, replacement, options
        from scipy.special import softmax
        config = json.loads((trained/"weights.json").read_text())
        scenarios = []
    news = pd.read_csv(news_path)
    if not news.known_by.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$",regex=True,na=False).all():
        raise ValueError("News timestamps must include an explicit timezone")
    if (news.first_fixture>news.last_fixture).any() or news.duplicated(["club","player_id","known_by"]).any():
        raise ValueError("Invalid fixture window or ambiguous news timestamp")
    news["known_by"] = pd.to_datetime(news.known_by,utc=True)
    if not news.status.isin(["out","suspended","available"]).all() or news.source_url.isna().any():
        raise ValueError("Invalid status or missing source")
    fixtures,starters = load_rosters()
    minutes = load_minutes(fixtures)
    raw = pd.read_csv(CACHE/"game_lineups.csv.gz",usecols=["game_id","club_id","player_id","player_name","position"])
    raw = raw[raw.game_id.isin(fixtures.game_id)].merge(fixtures[["game_id","date"]],on="game_id",validate="m:1")
    xg = pd.read_csv(ROOT/"data/enriched_matches.csv",parse_dates=["date"])
    fixtures = fixtures.merge(xg[KEYS+["home_xg","away_xg"]],on=KEYS,validate="1:1").sort_values("date")
    prices = pd.read_csv(ROOT/"results/transfer_shock/predictions.csv",parse_dates=["date"])
    fixtures = fixtures.merge(prices[KEYS+BASE+MARKET+["target"]],on=KEYS,how="left",validate="1:1")
    by_club = defaultdict(list)
    design,targets,dates = [],[],[]
    for r in fixtures.itertuples():
        exposures = []
        for club in [r.home_club_id,r.away_club_id]:
            apps = minutes.get((r.game_id,club),{})
            xi = starters.get((r.game_id,club),())
            if len(xi)!=11 or sum(apps.values())<900:
                exposures.append({})
                continue
            by_club[club].append((r.date,apps,set(xi)))
            exposures.append({p:min(m,90)/990 for p,m in apps.items() if m>0})
        if all(exposures):
            h,a = exposures
            design.extend([design_row(r.league,r.home_club_id,r.away_club_id,h,a,True),
                           design_row(r.league,r.away_club_id,r.home_club_id,a,h,False)])
            targets.extend([np.log1p(r.home_xg),np.log1p(r.away_xg)])
            dates.extend([r.date,r.date])
    dates = pd.DatetimeIndex(dates)
    details,shifts,swaps = [],[],[]
    for r in fixtures[fixtures.target.notna()].itertuples():
        day = r.date.strftime("%Y-%m-%d")
        cutoff = r.date-pd.Timedelta(days=1)
        applicable = news[(news.first_fixture<=day)&(news.last_fixture>=day)&
                          news.club.isin([r.home,r.away])&(news.known_by<=cutoff.tz_localize("UTC"))]
        if applicable.empty:
            continue
        applicable = applicable.sort_values("known_by").drop_duplicates(["club","player_id"],keep="last")
        absent = applicable[applicable.status!="available"]
        sel = dates<cutoff
        model,_ = fit([design[i] for i in np.flatnonzero(sel)],np.asarray(targets)[sel],
                      dates[sel],cutoff,0.5,730)
        vocab,coef = model
        past = raw[raw.date<cutoff].sort_values("date").dropna(subset=["position"])
        past = past.drop_duplicates(["club_id","player_id"],keep="last")
        names = dict(zip(past.player_id,past.player_name))
        shifts_xg = np.zeros(2)
        for side,(team,club) in enumerate([(r.home,r.home_club_id),(r.away,r.away_club_id)]):
            base = project(by_club[club],cutoff)
            subset = past[past.club_id==club]
            roles = dict(zip(subset.player_id,subset.position))
            excluded = set(absent.loc[absent.club==team,"player_id"])
            past_games = [g for g in by_club[club] if g[0]<cutoff]
            if learned:
                if cutoff<pd.Timestamp(config["cutoff"]):
                    raise ValueError("Scenario predates model training boundary")
                after,changes = replacement(base,excluded,roles,past_games,config["beta"])
                for p in sorted(excluded & base.keys()):
                    ids,x = options(p,base,excluded,roles,past_games)
                    if ids:
                        for i,q in zip(ids,softmax(x@config["beta"])):
                            scenarios.append(dict(date=day,team=team,absent=names.get(p,p),
                                candidate=names.get(i,i),same_position=roles.get(p)==roles.get(i),probability=q))
            else:
                after,changes = adjust(base,excluded,roles,past_games)
            actual = minutes.get((r.game_id,club),{})
            for p in sorted(base.keys()|actual.keys()|excluded):
                before = base.get(p,np.zeros(3))
                adjusted = after.get(p,np.zeros(3))
                details.append(dict(date=day,team=team,player_id=p,name=names.get(p,""),out=p in excluded,
                    usual_appearance=before[0],appearance=adjusted[0],start=adjusted[1],usual_minutes=before[2],minutes=adjusted[2],
                    actual_minutes=min(90,actual.get(p,0))))
            for p,i,m in changes:
                swaps.append(dict(date=day,team=team,absent=names.get(p,p),replacement=names.get(i,"unknown"),minutes=m))
            for p,v in base.items():
                change = (after[p][2]-v[2])/990
                for index,key in [(side,"attack"),(1-side,"vulnerability")]:
                    col = vocab.vocabulary_.get(f"player_{key}:{p}")
                    if col is not None:
                        shifts_xg[index] += change*coef[col]
        probs = np.array([[getattr(r,k) for k in BASE]])
        rates = inverse_market(probs[0])
        lograte = np.array([[rates["market_log_home_rate"],rates["market_log_away_rate"]]])
        # Head predicts log(1+xG); convert its difference to a multiplicative rate change.
        updated = np.maximum(.05,np.expm1(np.log1p(np.exp(lograte))+shifts_xg))
        adj = correct(probs,lograte,np.log(updated)-lograte,1)[0]
        shifts.append(dict(date=day,home=r.home,away=r.away,target=r.target,cutoff=str(cutoff),
                           **dict(zip(BASE,probs[0])),**dict(zip(CLASSES,adj)),
                           **{k:getattr(r,k) for k in MARKET}))
    if not shifts:
        raise ValueError("No matching dated reports in the v12 archive")
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [("players",details),("replacements",swaps),("predictions",shifts)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    if learned:
        pd.DataFrame(scenarios).to_csv(out/"scenarios.csv",index=False)
    pilot = pd.DataFrame(shifts)
    full = prices.assign(date=prices.date.dt.strftime("%Y-%m-%d")).merge(
        pilot[["date","home","away"]+CLASSES],on=["date","home","away"],how="left",validate="1:1")
    for c,k in zip(CLASSES,BASE):
        full[c] = full[c].fillna(full[k])
    metrics = []
    for label,frame in [("news",pilot),("archive",full)]:
        idx = np.arange(len(frame)),frame.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
        for model,cols in [("squad",CLASSES),("v12",BASE),("early_market",MARKET)]:
            p = frame[cols].to_numpy()
            np.testing.assert_allclose(p.sum(axis=1),1)
            metrics.append(dict(scope=label,model=model,n=len(frame),log_loss=-np.log(p[idx]).mean()))
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    players = pd.DataFrame(details)
    for col in ["usual_minutes","minutes"]:
        print(col,"MAE",abs(players[col]-players.actual_minutes).mean())
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news",type=Path,default=ROOT/"data/dated_squad_news.csv")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--learned",action="store_true")
    args = parser.parse_args()
    run(args.news,args.out or (ROOT/"results/learned_squad" if args.learned else OUT),args.learned)




"""Held-out stability of on-ball player values in StatsBomb's Leverkusen season."""
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from import_lineups import ROOT

CACHE = ROOT/"artifacts/rating_actions"
OUT = ROOT/"results/replacement_stints"
TEAM = "Bayer Leverkusen"
ACTIONS = {"Pass","Carry","Shot","Dribble","Dispossessed","Miscontrol","Interception",
           "Ball Recovery","Clearance","Duel","Foul Committed","Goal Keeper","Block"}
MOVES = {"Pass","Carry","Dribble"}


def zone(x,y):
    return min(7,int(x/15))+8*min(5,int(y/(80/6)))


def parse(match):
    events = json.loads((CACHE/f"{match['match_id']}.json").read_text(encoding="utf-8"))
    active,minutes,roles = {},defaultdict(float),{}
    actions = []
    end = max(e["minute"] for e in events if e["period"]<=2)
    for e in events:
        kind,team = e["type"]["name"],e["team"]["name"]
        if e["period"]>2:
            continue
        actor = e.get("player",{}).get("id")
        t = e["minute"]+e["second"]/60
        if team==TEAM:
            if kind=="Starting XI":
                for p in e["tactics"]["lineup"]:
                    pid = p["player"]["id"]
                    active[pid] = 0
                    roles[pid] = p["position"]["name"]
            if kind=="Substitution":
                new = e["substitution"]["replacement"]["id"]
                minutes[actor] += t-active.pop(actor)
                active[new] = t
                roles[new] = roles[actor]
            card = e.get("foul_committed",{}).get("card",e.get("bad_behaviour",{}).get("card",{}))
            if card.get("name") in {"Second Yellow","Red Card"} and actor in active:
                minutes[actor] += t-active.pop(actor)
        if kind not in ACTIONS or not actor or "location" not in e:
            continue
        payload = e.get(kind.lower().replace(" ","_"),{})
        x,y = e["location"][:2]
        ex,ey = payload.get("end_location",[x,y])[:2]
        outcome = payload.get("outcome",{}).get("name","")
        success = (not outcome if kind=="Pass" else outcome=="Complete" if kind=="Dribble" else True)
        actions.append(dict(period=e["period"],team=team,pid=actor,name=e["player"]["name"],
                            kind=kind,success=success,goal=kind=="Shot" and outcome=="Goal",
                            x=x,y=y,ex=ex,ey=ey,src=zone(x,y),dst=zone(ex,ey)))
    for p,start in active.items():
        minutes[p] += max(0,end-start)
    return actions,minutes,roles


def states(actions):
    features,targets = [],[]
    for i,a in enumerate(actions):
        f = {}
        for lag in range(3):
            if i<lag or actions[i-lag]["period"]!=a["period"]:
                break
            b = actions[i-lag]
            same = a["team"]==b["team"]
            f.update({f"{lag}_type":b["kind"],f"{lag}_same":float(same),f"{lag}_ok":float(b["success"]),
                      f"{lag}_zone":str(b["dst"]),f"{lag}_x":b["ex"]/120,f"{lag}_y":abs(b["ey"]-40)/40})
        future = [b for b in actions[i:i+10] if b["period"]==a["period"] and b["goal"]]
        features.append(f)
        targets.append([any((a["team"]==b["team"])==same for b in future) for same in (True,False)])
    return features,targets


def train(games):
    count,goals = np.zeros(48),np.zeros(48)
    moves = np.zeros((48,48))
    features,targets = [],[]
    for actions,_,_ in games:
        f,t = states(actions)
        features.extend(f)
        targets.extend(t)
        for a in actions:
            if a["kind"]=="Shot" or a["kind"] in MOVES:
                src = a["src"]
                count[src] += 1
                goals[src] += a["goal"]
                if a["kind"] in MOVES and a["success"]:
                    moves[src,a["dst"]] += 1
    # One terminal pseudo-event per zone shrinks the noisy transition probabilities.
    xt = np.linalg.solve(np.diag(count+1)-moves,goals)
    vec = DictVectorizer()
    matrix = vec.fit_transform(features)
    heads = [LogisticRegression(C=.25,max_iter=500).fit(matrix,np.asarray(targets)[:,i]) for i in [0,1]]
    return xt,vec,heads


def evaluate(games,xt,vec,heads):
    totals = defaultdict(lambda:np.zeros(3))
    names = {}
    for actions,minutes,roles in games:
        f,_ = states(actions)
        x = vec.transform(f)
        score,concede = [model.predict_proba(x)[:,1] for model in heads]
        for i,a in enumerate(actions):
            if a["team"]!=TEAM or roles.get(a["pid"],"Goalkeeper")=="Goalkeeper":
                continue
            p = a["pid"]
            names[p] = a["name"]
            if a["kind"] in MOVES and a["success"]:
                totals[p][0] += xt[a["dst"]]-xt[a["src"]]
            prev = actions[i-1] if i else None
            if prev and prev["period"]==a["period"] and not prev["goal"]:
                before = (score[i-1]-concede[i-1])*(1 if prev["team"]==TEAM else -1)
                totals[p][1] += score[i]-concede[i]-before
        for p,m in minutes.items():
            if roles[p]!="Goalkeeper":
                totals[p][2] += m
    return pd.DataFrame([dict(pid=p,name=names.get(p,""),minutes=m,xt90=90*t/m,vaep90=90*v/m)
                         for p,(t,v,m) in totals.items() if m>0])


def main():
    matches = sorted(json.loads((CACHE/"fixtures.json").read_text(encoding="utf-8")),key=lambda m:m["match_date"])
    assert len(matches)==34
    games = [parse(m) for m in matches]
    params = train(games[:12])
    first,last = [evaluate(g,*params) for g in (games[12:23],games[23:])]
    paired = first.merge(last,on=["pid","name"],suffixes=("_early","_late"),validate="1:1")
    paired = paired[(paired.minutes_early>=270)&(paired.minutes_late>=270)]
    OUT.mkdir(exist_ok=True,parents=True)
    paired.to_csv(OUT/"action_players.csv",index=False)
    for c in ["xt90","vaep90"]:
        print(c,len(paired),spearmanr(paired[c+"_early"],paired[c+"_late"]).statistic)
    print("training actions",sum(len(g[0]) for g in games[:12]))


if __name__=="__main__":
    main()

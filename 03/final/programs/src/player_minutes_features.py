"""Build player-match minute features at the historical forecast cutoff."""
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

from dated_squad import role_group
from full_squad_strength import projected
from import_lineups import CACHE, ROOT

ROLES = ["keeper","defender","midfield","attack"]
WINDOWS = [1,3,5,8,15]
HISTORY = [f"{kind}_{n}" for n in WINDOWS for kind in ["minutes","starts"]]+["days_since_play","history_size"]
CONTEXT = ["load7","load14","load30","rest","previous_europe","next_ucl","ucl_calendar_covered","coach_use","coach_games",
           "competition","opponent_elo","similar_start","similar_games","ineligible","questionable",
           "recent_injury","recent_return","home_indicator",*ROLES,
           *["formation_"+role for role in ROLES]]


# First conservative day of availability for the official UEFA group/league schedules.
UCL_PUBLISHED = {2023:pd.Timestamp("2023-09-03"),2024:pd.Timestamp("2024-09-01"),
                 2025:pd.Timestamp("2025-08-31")}


def metadata(fixtures):
    games = pd.read_csv(CACHE/"games.csv.gz",usecols=["game_id","date","home_club_id","away_club_id",
        "home_club_manager_name","away_club_manager_name","home_club_formation","away_club_formation","competition_type",
        "season","round","competition_id"],
        parse_dates=["date"])
    clubs = set(fixtures.home_club_id)|set(fixtures.away_club_id)
    cups = games.loc[games.competition_type.isin(["domestic_cup","international_cup"]) &
                     (games.home_club_id.isin(clubs)|games.away_club_id.isin(clubs)) &
                     games.date.between(fixtures.date.min()-pd.Timedelta(days=30),fixtures.date.max())]
    cup_ids = set(cups.game_id)
    usecols = ["game_id","player_club_id","player_id","minutes_played"]
    parts = pd.read_csv(CACHE/"appearances.csv.gz",usecols=usecols,chunksize=250000)
    cups_minutes = pd.concat([part[part.game_id.isin(cup_ids)] for part in parts])
    cups_minutes = cups_minutes.merge(cups[["game_id","date"]],on="game_id",validate="m:1")
    loads = list(cups_minutes.dropna(subset=["minutes_played"]).groupby("date",sort=True))
    euro = defaultdict(list)
    for r in cups[cups.competition_type.eq("international_cup")].itertuples():
        euro[r.home_club_id].append(r.date)
        euro[r.away_club_id].append(r.date)
    euro = {k:np.sort(np.array(v,dtype="datetime64[ns]")) for k,v in euro.items()}
    roster = pd.read_csv(CACHE/"game_lineups.csv.gz",usecols=["game_id","club_id","player_id","position","type"])
    roster = roster[roster.game_id.isin(fixtures.game_id)].copy()
    roster["role"] = roster.position.fillna("Central Midfield").map(role_group)
    positions = {(game,club):dict(zip(g.player_id,g.role)) for (game,club),g in roster.groupby(["game_id","club_id"],sort=False)}
    ucl = defaultdict(list)
    known_stage = cups[cups.competition_id.eq("CL")&cups.season.isin(UCL_PUBLISHED)&
                       cups["round"].str.startswith("Group",na=False)]
    for r in known_stage.itertuples():
        ucl[r.season,r.home_club_id].append(r.date)
        ucl[r.season,r.away_club_id].append(r.date)
    ucl = {key:np.sort(np.array(value,dtype="datetime64[ns]")) for key,value in ucl.items()}
    match_fields = ["game_id",*[f"{side}_club_{col}" for side in ["home","away"] for col in ["manager_name","formation"]]]
    return fixtures.merge(games[match_fields],on="game_id",validate="1:1"),positions,loads,euro,ucl


def dated_news():
    n = pd.read_csv(ROOT/"results/source_extension/team_news.csv",parse_dates=["date"])
    n["known_by"] = pd.to_datetime(n.known_by,utc=True)
    n = n[n.player_id.notna()&(n.known_by<n.date.dt.tz_localize("UTC"))].copy()
    n["player_id"] = n.player_id.astype(int)
    return dict(tuple(n.groupby(["game_id","club_id"])))


def formation_counts(formation, xi, roles):
    if isinstance(formation,str):
        groups = [int(x) for x in formation.split("-") if x.isdigit()]
        if len(groups)>=3 and sum(groups)==10:
            return (1,groups[0],sum(groups[1:-1]),groups[-1])
    counts = Counter(roles.get(p,"midfield") for p in xi)
    return tuple(counts[k] for k in ROLES) if counts["keeper"]==1 else (1,4,3,3)


def features(fixtures, xi, minutes):
    fx,positions,cups,euro,ucl = metadata(fixtures)
    news = dated_news()
    history = defaultdict(lambda:deque(maxlen=15))
    base_history = defaultdict(lambda:deque(maxlen=8))
    base_membership = {}
    load = defaultdict(deque)
    membership,last_seen,roles,last_play,last_injury = {},{},{},{},{}
    pending,cup_queue = deque(),deque(cups)
    elo = defaultdict(lambda:1500.)
    players,side_info = [],[]
    for day,batch in fx.groupby("date",sort=True):
        cutoff = day-pd.Timedelta(days=1)
        while cup_queue and cup_queue[0][0]<cutoff:
            date,g = cup_queue.popleft()
            for r in g.itertuples():
                load[r.player_id].append((date,min(130,r.minutes_played)))
        while pending and pending[0][0]<cutoff:
            date,side_updates,updates = pending.popleft()
            for club,started,apps,role,manager,form,opp_bin in side_updates:
                if len(apps)>=11 and sum(apps.values())>=900:
                    base_history[club].append((date,apps))
                    base_membership.update({p:club for p,m in apps.items() if m>0})
                if len(started)==11 and sum(apps.values())>=900:
                    history[club].append((date,started,apps,manager,form,opp_bin))
                for pid,r in role.items():
                    membership[pid],last_seen[pid],roles[pid] = club,date,r
                for pid,m in apps.items():
                    if m>0:
                        membership[pid],last_seen[pid] = club,date
                        last_play[pid] = date
                        load[pid].append((date,min(90,m)))
            for club,d in updates.items():
                elo[club] += d
        updates = defaultdict(float)
        side_updates = []
        for r in batch.itertuples():
            teams = r.home_club_id,r.away_club_id
            expected = 1/(1+10**((elo[teams[1]]-elo[teams[0]]-65)/400))
            score = (1+np.sign(r.home_goals-r.away_goals))/2
            updates[teams[0]] += 20*(score-expected)
            updates[teams[1]] -= 20*(score-expected)
            for club,opp,side in zip(teams,teams[::-1],["home","away"]):
                record = history[club]
                manager = record[-1][3] if record else ""
                form = record[-1][4] if record else (1,4,3,3)
                opp_bin = int(np.digitize(elo[opp]-elo[club],[-125,125]))
                known = news.get((r.game_id,club))
                flags = defaultdict(set)
                if known is not None:
                    for item in known.itertuples():
                        flags[item.player_id].add(item.status)
                        if item.status=="unavailable" and item.reason in {"Injured","Concussion"}:
                            last_injury[item.player_id] = item.known_by.tz_localize(None)
                baseline = projected(base_history[club],club,base_membership,day)
                candidate = {p for p,owner in membership.items() if owner==club and (day-last_seen[p]).days<=180}
                history_pool = candidate|set(baseline)
                candidate.update(flags)
                candidate.update(baseline)
                role_count = Counter(roles.get(p,"midfield") for p in candidate if "unavailable" not in flags[p])
                schedule = euro.get(club,np.array([],dtype="datetime64[ns]"))
                ix = schedule.searchsorted(cutoff.to_datetime64(),side="left")
                last_euro = min(45,(day-pd.Timestamp(schedule[ix-1])).days) if ix else 45
                year = int(r.season[:4])
                calendar_known = year in UCL_PUBLISHED and UCL_PUBLISHED[year]<cutoff
                upcoming = ucl.get((year,club),np.array([],dtype="datetime64[ns]"))
                following = upcoming.searchsorted(day.to_datetime64(),side="right")
                next_ucl = min(45,(pd.Timestamp(upcoming[following])-day).days) if calendar_known and following<len(upcoming) else 45
                actual_xi = set(xi.get((r.game_id,club),()))
                actual = minutes.get((r.game_id,club),{})
                valid = len(actual_xi)==11 and sum(actual.values())>=900
                side_info.append((r.game_id,club,side,form,bool(known is not None and
                                  known.status.eq("predicted_xi").any()),baseline,actual_xi,actual,valid))
                # Extra rows are kept for evaluation. Models are fitted and inferred on the dated candidate pool.
                for p in sorted(candidate|actual_xi|set(actual)):
                    was_candidate = p in candidate
                    record_size = len(record)
                    mins = np.array([min(90,v[2].get(p,0.)) for v in record])
                    starts = np.array([p in v[1] for v in record],dtype=float)
                    role = roles.get(p,"midfield")
                    if not was_candidate:
                        role = positions.get((r.game_id,club),{}).get(p,role)
                    row = dict(game_id=r.game_id,club_id=club,player_id=p,date=day,season=r.season,side=side,
                               in_pool=was_candidate,history_pool=p in history_pool,valid=valid,actual_minutes=min(90,actual.get(p,0.)),actual_start=int(p in actual_xi),
                               projected_xi="predicted_xi" in flags[p],role=role,
                               days_since_play=min(180,(day-last_play.get(p,day-pd.Timedelta(days=180))).days),
                               history_size=record_size)
                    for n in WINDOWS:
                        row[f"minutes_{n}"] = mins[-n:].mean() if record_size else 0.
                        row[f"starts_{n}"] = starts[-n:].mean() if record_size else 0.
                    loads = load[p]
                    while loads and (day-loads[0][0]).days>30 and len(loads)>20:
                        loads.popleft()
                    for n in [7,14,30]:
                        row[f"load{n}"] = sum(m for date,m in loads if (day-date).days<=n)
                    by_coach = [v for v in record if v[3]==manager]
                    similar = [v for v in record if v[5]==opp_bin]
                    injured = last_injury.get(p)
                    weighted = np.array([2**(-(day-v[0]).days/28) for v in list(record)[-8:]])
                    row["baseline_start"] = float(weighted@starts[-8:]/weighted.sum()) if len(weighted) else 0.
                    row.update(rest=min(60,(day-record[-1][0]).days) if record else 60,previous_europe=last_euro,
                               next_ucl=next_ucl,ucl_calendar_covered=calendar_known,
                               coach_use=sum(p in v[1] for v in by_coach)/(1+len(by_coach)),coach_games=len(by_coach),
                               competition=role_count[role],opponent_elo=elo[opp]-elo[club],
                               similar_start=sum(p in v[1] for v in similar)/(1+len(similar)),similar_games=len(similar),
                               ineligible="unavailable" in flags[p],questionable="questionable" in flags[p],
                               recent_injury=injured is not None and (day-injured).days<=30,
                               recent_return=injured is not None and last_play.get(p,pd.Timestamp("1900-01-01"))>injured
                                             and (day-injured).days<=30,
                               home_indicator=side=="home")
                    row.update({name:role==name for name in ROLES})
                    row.update({"formation_"+name:count for name,count in zip(ROLES,form)})
                    players.append(row)
                current_roles = positions.get((r.game_id,club),{})
                current_form = formation_counts(getattr(r,side+"_club_formation"),actual_xi,current_roles)
                current_manager = getattr(r,side+"_club_manager_name")
                side_updates.append((club,actual_xi,actual,current_roles,
                                     current_manager if pd.notna(current_manager) else "",current_form,opp_bin))
        pending.append((day,side_updates,updates))
    return pd.DataFrame(players),side_info

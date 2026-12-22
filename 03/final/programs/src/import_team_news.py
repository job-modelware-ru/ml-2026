"""Archive timestamped editorial lineup forecasts and injury/ban reports."""
import html
import re
from collections import defaultdict

import pandas as pd

from import_lineups import CACHE, KEYS, digest
from import_recent_events import OUT,fetch
from player_market import load_rosters
from player_skill_actions import normalize

ROOT_URL = "https://www.thestatszone.com"
ARTICLES = {20:"107042",22:"108482",23:"109118",24:"109839",25:"111520",
            26:"112405",27:"112647",28:"114306",29:"115045"}
CLUBS = {"Ipswich":"Ipswich Town","Leicester":"Leicester City","Spurs":"Tottenham",
         "Man City":"Manchester City","Man Utd":"Manchester Utd",
         "Newcastle":"Newcastle Utd","Nottingham Forest":"Nott'ham Forest"}
ALIASES = {"Man United":"Manchester Utd","Manchester United":"Manchester Utd",
           "Nottingham":"Nott'ham Forest","Tottenham Hotspur":"Tottenham","Wolverhampton":"Wolves"}


def clean(fragment):
    return " ".join(html.unescape(re.sub(r"<[^>]*>","",fragment)).split())


def article(week):
    prefix = "double-" if week in (24,25) else "blank-" if week==29 else ""
    url = f"{ROOT_URL}/fpl-2024-25-{prefix}gameweek-{week}-fixtures-team-news-predicted-line-ups-{ARTICLES[week]}"
    path = fetch(url,f"tsz-{week}.html")
    raw = path.read_text(encoding="utf-8")
    times = re.findall(r'<time\b[^>]*datetime="([^"]+)"[^>]*data-local-datetime="datetime"',raw)
    if not times:
        raise ValueError(f"No article date: {url}")
    published = pd.to_datetime(times[0],utc=True)
    updated = pd.to_datetime(times,utc=True).max()
    teams = defaultdict(list)
    team = ""
    for tag,content in re.findall(r"<(h3|p)\b[^>]*>(.*?)</\1>",raw,flags=re.S|re.I):
        line = clean(content)
        if tag.lower()=="h3":
            team = (CLUBS|ALIASES).get(line,line)
        elif re.match(r"^Predicted XI\b",line,re.I):
            body = line.partition(":")[2]
            teams[team] += [("predicted_xi",name.strip(),"") for name in re.split(r"[,;]",body) if name.strip()]
        elif line.startswith(("Unavailable:","Questionable:")):
            status,_,body = line.partition(":")
            facts = re.findall(r"([^,;()]+?)\s*\(([^()]*)\)",body)
            teams[team] += [(status.lower(),name.strip(" ."),reason.strip()) for name,reason in facts]
    return published,updated,url,digest(path),teams


def identify(label, roster):
    tokens = normalize(label)
    if not tokens:
        return None
    for test in (lambda n:n==tokens, lambda n:n[-len(tokens):]==tokens,
                 lambda n:set(tokens)<=set(n)):
        candidates = [p for p,variants in roster.items() if any(test(n) for n in variants)]
        if len(candidates)==1:
            return candidates[0]
        if len(candidates)>1:
            return None
    return None


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fx,starters = load_rosters()
    raw = pd.read_csv(CACHE/"games.csv.gz",usecols=["game_id","round"])
    fx = fx[fx.league.eq("epl")&fx.season.eq("2024-2025")].merge(raw,on="game_id",validate="1:1")
    seasons = pd.read_csv(CACHE/"game_lineups.csv.gz",usecols=["game_id","club_id","player_id","player_name"])
    sides = pd.concat([fx[["game_id","date",s+"_club_id"]].set_axis(["game_id","date","club_id"],axis=1)
                       for s in ["home","away"]])
    seasons = seasons.merge(sides,on=["game_id","club_id"],validate="m:1")
    bios = pd.read_csv(CACHE/"dynamic_players.csv.gz",usecols=["player_id","name","first_name","last_name"]).set_index("player_id")
    sources,entries,audit = [],[],[]
    for week in ARTICLES:
        pub,updated,url,sha,teams = article(week)
        sources.append(dict(week=week,published_at=pub,known_by=updated,url=url,sha256=sha,team_sections=len(teams)))
        fixtures = fx[fx["round"].eq(f"{week}. Matchday")].sort_values("date")
        for r in fixtures.itertuples():
            # Only primary numbered fixtures. A postponed match after the original week needs a fresher report.
            until = r.date.tz_localize("UTC")
            if not updated < until <= updated+pd.Timedelta(days=5):
                continue
            for team,club in [(r.home,r.home_club_id),(r.away,r.away_club_id)]:
                if team not in teams:
                    continue
                prev = seasons[(seasons.club_id==club)&(seasons.date<updated.tz_localize(None).normalize())]
                roster = defaultdict(set)
                for p,name in prev[["player_id","player_name"]].drop_duplicates().itertuples(index=False,name=None):
                    roster[p].add(normalize(name))
                    if p in bios.index:
                        person = bios.loc[p]
                        if pd.notna(person.last_name):
                            roster[p].add(normalize(person.last_name))
                        if pd.notna(person["name"]):
                            roster[p].add(normalize(person["name"]))
                actual = set(starters.get((r.game_id,club),()))
                predicted = []
                base = {k:getattr(r,k) for k in KEYS}
                for status,label,reason in teams[team]:
                    p = identify(label,roster)
                    entries.append(dict(**base,week=week,game_id=r.game_id,team=team,club_id=club,
                                        known_by=updated,status=status,player_label=label,player_id=p,
                                        reason=reason,started=(p in actual) if p is not None else None,source_url=url))
                    if status=="predicted_xi":
                        predicted.append(p)
                distinct = set(p for p in predicted if p is not None)
                audit.append(dict(**base,team=team,game_id=r.game_id,known_by=updated,
                                  names=len(predicted),linked=len(distinct),correct=len(distinct&actual),
                                  full_xi=len(predicted)==len(distinct)==11))
    pd.DataFrame(sources).to_csv(OUT/"team_news_sources.csv",index=False)
    obs = pd.DataFrame(entries).astype({"player_id":"Int64"})
    obs.to_csv(OUT/"team_news.csv",index=False)
    reasons = {"Injured":"out","Concussion":"out","Suspended":"suspended","Disciplinary":"suspended"}
    absences = obs[obs.player_id.notna()&obs.status.eq("unavailable")&obs.reason.isin(reasons)].copy()
    absences["status"] = absences.reason.map(reasons)
    absences["first_fixture"] = absences["last_fixture"] = absences.date.dt.strftime("%Y-%m-%d")
    absences["known_by"] = absences.known_by.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    absences = absences.rename(columns={"team":"club","player_label":"player_name"})
    fields = ["club","player_id","player_name","status","known_by","first_fixture","last_fixture","source_url"]
    if absences.duplicated(["club","player_id","known_by"]).any():
        raise ValueError("Ambiguous absence from the same editorial snapshot")
    absences[fields].to_csv(OUT/"editorial_absences.csv",index=False)
    check = pd.DataFrame(audit)
    check.to_csv(OUT/"team_news_coverage.csv",index=False)
    print("matches",obs.game_id.nunique(),"sides",len(check),"full XIs",int(check.full_xi.sum()),
          "average overlap on full XIs",check.loc[check.full_xi,"correct"].mean())
    print(obs.groupby(["status","reason"],dropna=False).player_id.agg(["size","count"]).to_string())


if __name__=="__main__":
    main()

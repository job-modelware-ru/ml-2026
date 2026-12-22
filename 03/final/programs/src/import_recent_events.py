"""Import audited recent shot and player-match data without replacing the old benchmark."""
import subprocess

import numpy as np
import pandas as pd

from import_lineups import CACHE, KEYS, ROOT, digest
from player_market import load_rosters
from replacement_stints import ALIASES, fit_data
from player_skill_actions import resolver

LOCAL = CACHE/"extension"
OUT = ROOT/"results/source_extension"
LEAGUES = {"epl":"epl","laliga":"la-liga","bundesliga":"bundesliga"}
TEAM_NAMES = {**ALIASES,"Hamburger SV":"Hamburg","Real Oviedo":"Oviedo"}


def fetch(url, name):
    LOCAL.mkdir(exist_ok=True,parents=True)
    path = LOCAL/name
    if not path.is_file() or path.stat().st_size==0:
        temp = path.with_suffix(path.suffix+".tmp")
        subprocess.run(["curl","-fsSL","--retry","2","--max-time","120",url,"-o",str(temp)],check=True)
        temp.replace(path)
    return path


def sources(league, alias, year, calendar, rosters):
    frames, provenance = {},[]
    for kind in ["fixtures","shots","appearances"]:
        url = f"https://www.xgtables.io/history/{alias}/{year}/{kind}.csv"
        path = fetch(url,f"{alias}_{year}_{kind}.csv")
        frames[kind] = pd.read_csv(path)
        provenance.append(dict(league=league,year=year,kind=kind,url=url,sha256=digest(path),rows=len(frames[kind])))
    fixture = frames["fixtures"].assign(league=league,season=f"{year}-{year+1}")
    fixture["date"] = pd.to_datetime(fixture.date)
    for side in ["home","away"]:
        fixture[side] = fixture[side].replace(TEAM_NAMES)
        assert fixture[side].notna().all()
    fixture[["source_h","source_a"]] = fixture.score.str.extract(r"^(\d+)-(\d+)$").astype(int)
    cols = KEYS+["game_id","source_date","home_goals","away_goals"]
    # Ordered pair identifies a single league fixture. Validate dates and final scores separately.
    aligned = calendar.loc[(calendar.league==league)&calendar.season.eq(f"{year}-{year+1}"),cols].merge(
        fixture,on=["league","season","home","away"],how="outer",suffixes=("","_feed"),indicator=True,validate="1:1")
    if not aligned._merge.eq("both").all():
        raise ValueError(aligned.loc[aligned._merge.ne("both"),KEYS+["_merge"]].to_string(index=False))
    scores_ok = aligned.home_goals.eq(aligned.source_h)&aligned.away_goals.eq(aligned.source_a)
    dates_ok = aligned.date.eq(aligned.date_feed)|pd.to_datetime(aligned.source_date).eq(aligned.date_feed)
    if not (scores_ok&dates_ok).all():
        raise ValueError(aligned.loc[~(scores_ok&dates_ok),KEYS+["date_feed","score","home_goals","away_goals"]].to_string(index=False))
    crosswalk = aligned[KEYS+["fixture_id","understat_id","game_id"]]
    shots = frames["shots"].merge(crosswalk,on=["fixture_id","understat_id"],validate="m:1")
    if len(shots)!=len(frames["shots"]) or not shots.shot_id.is_unique:
        raise ValueError("Unmatched or duplicate shots")
    if not (shots.side.isin(["h","a"])&shots.minute.ge(0)&shots.understat_xg.between(0,1)).all():
        raise ValueError("Invalid shot data")
    players = frames["appearances"].merge(crosswalk,on=["fixture_id","understat_id"],validate="m:1")
    if len(players)!=len(frames["appearances"]) or players.duplicated(["game_id","player_id"]).any():
        raise ValueError("Unmatched or duplicate player matches")
    clubs = calendar.set_index("game_id")[["home_club_id","away_club_id"]].to_dict("index")
    players["tm_player_id"] = pd.array([
        rosters[(r.game_id,clubs[r.game_id][("home" if r.side=="h" else "away")+"_club_id"])](r.player)
        for r in players.itertuples()],dtype="Int64")
    shot_count = shots.groupby("game_id").size()
    player_count = players.groupby("game_id").size()
    aligned["shots"] = aligned.game_id.map(shot_count).fillna(0).astype(int)
    aligned["player_rows"] = aligned.game_id.map(player_count).fillna(0).astype(int)
    linked_count = players.groupby("game_id").tm_player_id.count()
    aligned["linked_player_rows"] = aligned.game_id.map(linked_count).fillna(0).astype(int)
    shot_format = shots.rename(columns={"shot_id":"id","understat_xg":"xG","side":"venue",
                                       "home":"home_team","away":"away_team","assisted_by":"player_assisted"})
    shot_format["season"] = year
    shot_format = shot_format.merge(aligned[["game_id","home_goals","away_goals"]],on="game_id",validate="m:1")
    return aligned,shot_format,players,provenance


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    calendar,xi = load_rosters(include_2025_26=True)
    scope = calendar[calendar.season.isin(["2024-2025","2025-2026"])]
    apps = pd.read_csv(CACHE/"appearances.csv.gz",usecols=["game_id","player_club_id","player_id","player_name"])
    rosters = {key:resolver(g) for key,g in apps[apps.game_id.isin(scope.game_id)].groupby(["game_id","player_club_id"])}
    audits, provenance = [],[]
    shots_by_league = {key:[] for key in LEAGUES}
    for league,alias in LEAGUES.items():
        for year in [2024,2025]:
            joined,shots,players,sources_used = sources(league,alias,year,calendar,rosters)
            audits.append(joined)
            provenance.extend(sources_used)
            shots_by_league[league].append(shots)
            players.to_csv(LOCAL/f"{league}_{year}_linked_players.csv.gz",index=False)
    cols = ["id","minute","xG","season","home_team","away_team","home_goals","away_goals","venue"]
    for league,parts in shots_by_league.items():
        old = pd.read_csv(CACHE/f"{league}_minute_shots.csv.gz")
        data = pd.concat([old[old.season<2024],*[part[cols] for part in parts]],ignore_index=True)
        data.to_csv(LOCAL/f"{league}_minute_shots.csv.gz",index=False)
        pd.concat(parts,ignore_index=True).to_csv(LOCAL/f"{league}_linked_shots.csv.gz",index=False)
    _,_,_,_,stints = fit_data(scope,xi,shot_directory=LOCAL)
    _,_,_,_,old = fit_data(scope[scope.season=="2024-2025"],xi)
    audit = pd.concat(audits).merge(stints[["game_id","status","stints"]],on="game_id",validate="1:1")
    audit = audit.merge(old[["game_id","status","stints"]],on="game_id",how="left",suffixes=("","_old"),validate="1:1")
    info = pd.read_csv(CACHE/"games.csv.gz",usecols=["game_id","referee","stadium"])
    audit = audit.merge(info,on="game_id",validate="1:1")
    fields = KEYS+["game_id","understat_id","date_feed","shots","player_rows","linked_player_rows","status","stints",
                  "status_old","stints_old","totals_unreliable","referee","stadium"]
    audit[fields].to_csv(OUT/"event_coverage.csv",index=False)
    pd.DataFrame(provenance).to_csv(OUT/"event_sources.csv",index=False)
    summary = audit.assign(shot_match=audit.shots.gt(0),reconstructed=audit.status.eq("used"),
                           old_reconstructed=audit.status_old.eq("used"))
    print(summary.groupby("season").agg(fixtures=("game_id","size"),shots=("shots","sum"),
          shot_matches=("shot_match","sum"),player_rows=("player_rows","sum"),linked_players=("linked_player_rows","sum"),reconstructed=("reconstructed","sum"),
          stints=("stints","sum"),old_reconstructed=("old_reconstructed","sum"),old_stints=("stints_old","sum"),
          referees=("referee","count")).to_string(),flush=True)
    print(audit.groupby(["season","status"]).size().to_string())


if __name__=="__main__":
    main()

"""Link external FC 25 ratings and match-level xGOT to the project calendar."""
import pandas as pd

from import_lineups import CACHE, KEYS, digest
from import_recent_events import OUT,fetch
from import_team_news import CLUBS,identify
from player_market import load_rosters
from player_skill_actions import normalize

FPL_BASE = ("https://raw.githubusercontent.com/dawiddrymel-lab/FPL_data/"
            "ddbc2f3a3cde1baa736ffb7ea3e024eee1fea61f/data/2024-2025")
FC_URL = "https://raw.githubusercontent.com/Radzim/football_data/076dbb1e76413c93582385d8e56f18384dc6bee9/sofifa.csv"

EA_ARCHIVE = {
    21: ("Ruzsel/Fifa-21-Python-Data-Cleaning/4577e09ca2c323b454ab3d2dc880eab738750131/Fifa21_fix.csv",
         ["ID","Name","LongName","↓OVA","POT","Positions"], "utf-8"),
    22: ("abineshta/FIFA-22-complete-player-dataset-EDA/4f610dc59f001a79a148c1e5f6a082d304c16d7d/players_22.csv",
         ["sofifa_id","short_name","long_name","overall","potential","player_positions","dob"], "utf-8"),
    23: ("MithileshAnavkar/FOOTEM/d361b4fe145054d973b0b6f0dcedbab9cbdb9a5a/Data/players_fifa23.csv",
         ["ID","Name","FullName","Overall","Potential","Positions"], "utf-8"),
    24: ("stephensoccer/EA-Sports-FC-24-Players-Data/fa16d9bd06b5afd9c56fc8a1f282ece855a9edde/FC%2024%20Players%20Data.csv",
         ["player_id","name","name","overall_rating","potential","positions","dob"], "latin-1"),
}


def source(url, name, audit, *, encoding="utf-8"):
    file = fetch(url,name)
    frame = pd.read_csv(file,encoding=encoding)
    audit.append(dict(url=url,sha256=digest(file),rows=len(frame)))
    return frame


def match_stats(fixtures,audit):
    teams = source(FPL_BASE+"/teams/teams.csv","fpl_teams.csv",audit).set_index("code")
    players = source(FPL_BASE+"/players/players.csv","fpl_players.csv",audit)
    matches = source(FPL_BASE+"/matches/matches.csv","fpl_matches.csv",audit)
    stats = source(FPL_BASE+"/playermatchstats/playermatchstats.csv","fpl_player_matches.csv",audit)
    matches = matches.rename(columns={"home_score":"src_home","away_score":"src_away"})
    aliases = {**CLUBS,"Man Utd":"Manchester Utd","Nott'm Forest":"Nott'ham Forest"}
    matches["home"] = matches.home_team.map(teams.name).replace(aliases)
    matches["away"] = matches.away_team.map(teams.name).replace(aliases)
    matches["date"] = pd.to_datetime(matches.kickoff_time,format="mixed").dt.normalize()
    s = fixtures[fixtures.league.eq("epl")&fixtures.season.eq("2024-2025")]
    fields = KEYS+["game_id","source_date","home_goals","away_goals"]
    joined = s[fields].merge(matches[["date","home","away","match_id","src_home","src_away","fotmob_id"]],
                            on=["home","away"],how="left",suffixes=("","_feed"),validate="1:1")
    ok = (joined.home_goals.eq(joined.src_home)&joined.away_goals.eq(joined.src_away)
          &(joined.date.eq(joined.date_feed)|pd.to_datetime(joined.source_date).eq(joined.date_feed)))
    joined["linked"] = ok
    linked = joined[ok]
    stats = stats.merge(players,on="player_id",validate="m:1").merge(
        linked[KEYS+["game_id","match_id","fotmob_id"]],on="match_id",validate="m:1")
    if stats.duplicated(["game_id","player_id"]).any():
        raise ValueError("Duplicate provider players")

    apps = pd.read_csv(CACHE/"appearances.csv.gz",usecols=["game_id","player_id","player_name","minutes_played"])
    apps = apps[apps.game_id.isin(linked.game_id)&apps.minutes_played.gt(0)]
    rosters = {k:{p:{normalize(n)} for p,n in zip(g.player_id,g.player_name)} for k,g in apps.groupby("game_id")}
    def identify_stats(r):
        roster = rosters.get(r.game_id,{})
        opts = [f"{r.first_name} {r.second_name}",r.web_name,r.second_name]
        found = {p for label in opts if pd.notna(label) for p in [identify(label,roster)] if p is not None}
        return next(iter(found)) if len(found)==1 else None
    stats["tm_player_id"] = pd.array([identify_stats(r) for r in stats.itertuples()],dtype="Int64")
    stats["played"] = stats.minutes_played.gt(0)
    # Match-level source zeros for other positions are not keeper observations.
    keepers = stats[stats.position.str.lower().eq("goalkeeper")&stats.played&stats.xgot_faced.notna()].copy()
    keepers[KEYS+["game_id","fotmob_id","player_id","tm_player_id","web_name",
                 "minutes_played","saves","goals_conceded","xgot_faced","goals_prevented",
                 "sweeper_actions","high_claim"]].to_csv(OUT/"goalkeeper_xgot.csv",index=False)
    cols = KEYS+["game_id","player_id","tm_player_id","web_name","position","minutes_played","xg","xa","xgot",
                 "final_third_passes","chances_created","successful_dribbles","tackles","interceptions","recoveries"]
    stats.loc[stats.played,cols].to_csv(OUT/"epl_player_actions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    counts = stats[stats.played].groupby("game_id").tm_player_id.agg(["size","count"])
    joined["player_rows"] = joined.game_id.map(counts["size"]).fillna(0).astype(int)
    joined["linked_player_rows"] = joined.game_id.map(counts["count"]).fillna(0).astype(int)
    joined[KEYS+["game_id","match_id","linked","player_rows","linked_player_rows"]].to_csv(OUT/"xgot_fixture_audit.csv",index=False)
    print("FPL fixtures",len(linked),"player matches",stats.played.sum(),"linked",stats[stats.played].tm_player_id.notna().sum(),
          "keeper rows",len(keepers),"linked",keepers.tm_player_id.notna().sum(),"fixture count",keepers.game_id.nunique())


def fc_ratings(audit):
    fc = source(FC_URL,"fc25.csv",audit)
    fc["date"] = pd.to_datetime(fc.version,unit="D",origin="1899-12-30")
    fc["birth"] = pd.to_datetime(fc.dob,unit="D",origin="1899-12-30")
    bio = pd.read_csv(CACHE/"dynamic_players.csv.gz",usecols=["player_id","name","first_name","last_name","date_of_birth"],
                      parse_dates=["date_of_birth"]).dropna(subset=["date_of_birth"])
    rosters = {}
    for born,g in bio.groupby("date_of_birth"):
        rosters[born] = {r.player_id:{normalize(r.name),normalize(f"{r.first_name} {r.last_name}")}
                         for r in g.itertuples()}
    def identify_fc(r):
        group = rosters.get(r.birth,{})
        # Same date of birth and full name or known short name, unique within that date.
        variants = {normalize(str(r.name).removesuffix(" -")),normalize(r.full_name)}
        candidate = [p for p,values in group.items() if variants&values]
        return candidate[0] if len(candidate)==1 else None
    fc["tm_player_id"] = pd.array([identify_fc(r) for r in fc.itertuples()],dtype="Int64")
    result = fc[fc.tm_player_id.notna()].copy()
    result = result.drop_duplicates(["tm_player_id","date","playerid"])
    ambiguous = result.duplicated(["tm_player_id","date"],keep=False)
    print("FC25 ambiguous links excluded",int(ambiguous.sum()))
    result = result.loc[~ambiguous]
    cols = ["tm_player_id","playerid","name","date","positions","club_name","club_league_name","overall_rating",
            "potential","finishing","short_passing","defensive_awareness","gk_reflexes"]
    result[cols].to_csv(OUT/"fc25_ratings.csv",index=False)
    print("FC25 raw",len(fc),"linked",len(result),"snapshot",result.date.unique())

    result["edition"] = 25
    historical = [result]
    anchors = result.drop_duplicates("playerid",keep=False).set_index("playerid")
    for edition,(path,fields,encoding) in EA_ARCHIVE.items():
        raw = source("https://raw.githubusercontent.com/"+path,f"fc{edition}.csv",audit,encoding=encoding)
        rows = raw[fields].set_axis(["playerid","name","full_name","overall_rating","potential","positions"]
                                    +(["dob"] if len(fields)==7 else []),axis=1).drop_duplicates()
        rows = rows.drop_duplicates("playerid",keep=False)
        if "dob" in rows:
            rows["birth"] = pd.to_datetime(rows.dob,format="mixed",errors="coerce")
            if pd.api.types.is_numeric_dtype(rows.dob):
                rows["birth"] = pd.to_datetime(rows.dob,unit="D",origin="1899-12-30",errors="coerce")
            link = [identify_fc(r) for r in rows.itertuples()]
        else:
            link = []
            for r in rows.itertuples():
                anchor = anchors.loc[r.playerid] if r.playerid in anchors.index else None
                if anchor is None:
                    link.append(None)
                    continue
                names = {normalize(str(n).removesuffix(" -")) for n in [anchor["name"],anchor["full_name"]]}
                candidate_names = {normalize(n) for n in [r.name,r.full_name]}
                link.append(int(anchor.tm_player_id) if names&candidate_names else None)
        rows["tm_player_id"] = pd.array(link,dtype="Int64")
        rows["edition"] = edition
        rows["date"] = pd.NaT
        historical.append(rows.loc[rows.tm_player_id.notna()].drop_duplicates("tm_player_id",keep=False))
    combined = pd.concat(historical,ignore_index=True)
    combined[["edition","date","tm_player_id","playerid","name","positions","overall_rating","potential"]].to_csv(
        OUT/"historical_ea_ratings.csv",index=False)
    print("Historical links by edition",combined.edition.value_counts().sort_index().to_dict(),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fx,_ = load_rosters()
    audit = []
    match_stats(fx,audit)
    fc_ratings(audit)
    pd.DataFrame(audit).to_csv(OUT/"player_source_manifest.csv",index=False)


if __name__=="__main__":
    main()

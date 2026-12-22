"""Prepare the optional Understat shot archive for the player-rating experiment."""
import pandas as pd
import rdata
from import_lineups import CACHE, digest

LEAGUES = {"epl": "epl", "bundesliga": "bundesliga", "laliga": "la_liga"}


def prepare(league, name, *, skills=False):
    expected = {
        "epl": "39be54a6c4b5c7175188de8880c0c4ea563706e74b732af9f387e3a554f874a6",
        "bundesliga": "b159de4752af83db6abf3e8f00089c4d9b72c1cac78d94bea4bd3a19a367f781",
        "la_liga": "c938a67ba858fd7faa7d838c8bbcd8d943b0d27bb428272d5333c09758424e90",
    }
    path = CACHE / f"{name}_shot_data.rds"
    if digest(path) != expected[name]:
        raise ValueError(f"Unexpected shot archive: {name}")
    obj = rdata.parser.parse_file(path).object
    columns = rdata.conversion.convert(obj.attributes)["names"]
    needed = ["minute", "id", "xG", "h_a", "season", "home_team", "away_team",
              "home_goals", "away_goals", "home_away"]
    if skills:
        needed += ["player", "player_assisted", "result", "situation"]
    frame = pd.DataFrame({col: rdata.conversion.convert(val, default_encoding="utf-8")
                          for col, val in zip(columns, obj.value) if col in needed})
    frame = frame.loc[frame.season.between(2019, 2024)].copy()
    frame["venue"] = frame.home_away.fillna(frame.h_a)
    suffix = "skill_shots" if skills else "minute_shots"
    frame.drop(columns=["home_away", "h_a"]).to_csv(CACHE / f"{league}_{suffix}.csv.gz", index=False)


if __name__ == "__main__":
    for league, name in LEAGUES.items():
        prepare(league, name)

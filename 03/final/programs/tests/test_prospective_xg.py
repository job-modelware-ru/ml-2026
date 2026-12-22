import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiment import CLASSES
from prospective_xg_evaluation import (
    CONFIG,
    audit_future_data,
    paired_comparison,
    prospective_split,
    verify_lock,
)


def tiny_complete_future() -> pd.DataFrame:
    rows = []
    schedules = {
        "2025-2026": [("2025-08-10", "a", "b"), ("2026-02-10", "b", "a")],
        "2026-2027": [("2026-08-10", "a", "b"), ("2026-11-10", "b", "a")],
    }
    for season, fixtures in schedules.items():
        for date, home, away in fixtures:
            rows.append(
                {
                    "league": "test",
                    "season": season,
                    "date": date,
                    "home": home,
                    "away": away,
                    "home_goals": 1,
                    "away_goals": 0,
                    "home_xg": 1.2,
                    "away_xg": 0.7,
                }
            )
    return pd.DataFrame(rows)


class ProspectiveXGTests(unittest.TestCase):
    def test_lock_matches_every_frozen_file(self):
        lock = verify_lock()
        self.assertEqual(lock["protocol_commit"], "6b1cc75d88151bad3050ad7c7569e9f92b3fb6da")
        self.assertEqual(lock["config"], CONFIG)
        self.assertGreaterEqual(len(lock["files"]), 7)
        tampered = json.loads(json.dumps(lock))
        first_file = next(iter(tampered["files"]))
        tampered["files"][first_file] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad_lock.json"
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "official evaluation is disabled"):
                verify_lock(path)

    def test_audit_accepts_complete_double_round_and_rejects_duplicate(self):
        frame = tiny_complete_future()
        normalized, audit = audit_future_data(
            frame,
            leagues=["test"],
            seasons=["2025-2026", "2026-2027"],
            expected_matches={"test": 2},
            expected_teams={"test": 2},
            minimum_xg_coverage=0.995,
        )
        self.assertEqual(len(normalized), 4)
        self.assertEqual(audit["status"], "eligible")
        self.assertEqual(audit["post_lock_rows"], 1)
        duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit_future_data(
                duplicate,
                leagues=["test"],
                seasons=["2025-2026", "2026-2027"],
                expected_matches={"test": 3},
                expected_teams={"test": 2},
            )

    def test_audit_rejects_low_xg_coverage(self):
        frame = tiny_complete_future()
        frame.loc[0, ["home_xg", "away_xg"]] = np.nan
        with self.assertRaisesRegex(ValueError, "xG coverage"):
            audit_future_data(
                frame,
                leagues=["test"],
                seasons=["2025-2026", "2026-2027"],
                expected_matches={"test": 2},
                expected_teams={"test": 2},
                minimum_xg_coverage=0.995,
            )

    def test_split_excludes_warmup_from_classifier_training(self):
        frame = pd.DataFrame(
            {
                "league": ["epl"] * 4,
                "season": ["2024-2025", "2025-2026", "2026-2027", "2026-2027"],
                "date": pd.to_datetime(["2025-05-01", "2026-05-01", "2026-09-01", "2026-10-20"]),
            }
        )
        train, warmup, test = prospective_split(frame, "epl")
        self.assertEqual(train.season.tolist(), ["2024-2025", "2025-2026"])
        self.assertEqual(warmup.date.dt.strftime("%Y-%m-%d").tolist(), ["2026-09-01"])
        self.assertEqual(test.date.dt.strftime("%Y-%m-%d").tolist(), ["2026-10-20"])

    def test_equal_league_comparison_is_deterministic(self):
        rows = []
        full_home_probability = {"epl": 0.6, "bundesliga": 0.4, "laliga": 0.5}
        for league in CONFIG["leagues"]:
            for index, date in enumerate(["2026-10-20", "2026-10-28"]):
                for model, home_probability in [
                    ("baseline", 0.5),
                    ("full", full_home_probability[league]),
                ]:
                    remainder = 1 - home_probability
                    rows.append(
                        {
                            "league": league,
                            "season": CONFIG["evaluation_season"],
                            "date": date,
                            "home": f"h{index}",
                            "away": f"a{index}",
                            "target": "H",
                            "model": model,
                            "A": remainder / 2,
                            "D": remainder / 2,
                            "H": home_probability,
                        }
                    )
        predictions = pd.DataFrame(rows)
        first = paired_comparison(predictions, repeats=200, seed=42)
        second = paired_comparison(predictions, repeats=200, seed=42)
        pd.testing.assert_frame_equal(first, second)
        league_rows = first[~first.primary]
        primary = first[first.primary].iloc[0]
        self.assertAlmostEqual(float(primary.delta), float(league_rows.delta.mean()), places=14)
        self.assertEqual(int(primary.n_matches), 6)
        self.assertEqual(set(CLASSES), {"A", "D", "H"})


if __name__ == "__main__":
    unittest.main()

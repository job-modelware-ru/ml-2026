import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from import_confirmatory_data import normalize_football_data


class ConfirmatoryImportTests(unittest.TestCase):
    def test_overlap_audit_is_exact(self):
        manifest = json.loads(
            (ROOT / "data/confirmatory_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["normalized_rows"], 686)
        self.assertEqual(manifest["league_rows"], {"bundesliga": 306, "laliga": 380})
        for audit in manifest["overlap_audit"]:
            self.assertEqual(audit["status"], "exact_match")
            self.assertEqual(audit["unmatched_rows"], 0)
            self.assertEqual(audit["score_mismatches"], 0)
            self.assertEqual(audit["project_rows"], audit["source_rows"])

    def test_confirmatory_fixture_integrity(self):
        frame = pd.read_csv(ROOT / "data/confirmatory_matches.csv", parse_dates=["date"])
        self.assertEqual(frame.groupby("league").size().to_dict(), {"bundesliga": 306, "laliga": 380})
        self.assertEqual(set(frame["season"]), {"2025-2026"})
        self.assertFalse(frame.duplicated(["league", "season", "home", "away"]).any())
        self.assertFalse((frame["home"] == frame["away"]).any())
        self.assertTrue(frame[["date", "home", "away", "home_goals", "away_goals"]].notna().all().all())
        self.assertTrue((frame[["home_goals", "away_goals"]] >= 0).all().all())
        self.assertEqual(
            frame.groupby("league").apply(
                lambda group: len(set(group["home"]) | set(group["away"])),
                include_groups=False,
            ).to_dict(),
            {"bundesliga": 18, "laliga": 20},
        )

    def test_source_aliases_are_normalized(self):
        raw = pd.DataFrame(
            {
                "Date": ["01/08/2025", "02/08/2025"],
                "HomeTeam": ["FC Koln", "Ein Frankfurt"],
                "AwayTeam": ["M'gladbach", "St Pauli"],
                "FTHG": [1, 2],
                "FTAG": [0, 2],
            }
        )
        normalized = normalize_football_data(raw, "bundesliga", "2025-2026")
        self.assertEqual(normalized["home"].tolist(), ["Köln", "Eint Frankfurt"])
        self.assertEqual(normalized["away"].tolist(), ["Gladbach", "St. Pauli"])


if __name__ == "__main__":
    unittest.main()

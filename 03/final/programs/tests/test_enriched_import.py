import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from import_enriched_data import audit_against_project, normalize_schedule, project_history


class EnrichedImportTests(unittest.TestCase):
    def test_saved_import_is_an_exact_fixture_match(self):
        enriched = pd.read_csv(ROOT / "data/enriched_matches.csv")
        audit = audit_against_project(enriched, project_history())
        self.assertEqual(audit["status"], "exact_match")
        self.assertEqual(audit["matched_rows"], 6396)
        self.assertEqual(audit["unmatched_rows"], 0)
        self.assertEqual(audit["score_mismatches"], 0)

    def test_manifest_records_the_only_missing_xg_fixture(self):
        manifest = json.loads((ROOT / "data/enriched_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["normalized_rows"], 6396)
        self.assertEqual(manifest["xg_complete_rows"], 6395)
        self.assertEqual(manifest["xg_missing_rows"], 1)
        missing = manifest["missing_xg_fixtures"][0]
        self.assertEqual(
            (missing["league"], missing["season"], missing["date"], missing["home"], missing["away"]),
            ("bundesliga", "2021-2022", "2022-03-18", "Bochum", "Gladbach"),
        )

    def test_normalizer_preserves_missing_xg_and_excludes_playoff(self):
        raw = pd.DataFrame(
            {
                "date": ["2020-01-01", "2020-01-02"],
                "home": ["a", "b"],
                "away": ["b", "c"],
                "score": ["1–0", "2–1"],
                "xg": [None, 1.5],
                "xg_1": [None, 0.8],
                "round": ["Bundesliga", "German 1/2 Relegation/Promotion play-offs"],
            }
        )
        result, audit = normalize_schedule(raw, "bundesliga", "2019-2020")
        self.assertEqual(len(result), 1)
        self.assertTrue(pd.isna(result.iloc[0].home_xg))
        self.assertEqual(audit["xg_missing_rows"], 1)
        self.assertEqual(audit["excluded_completed_nonleague"], 1)


if __name__ == "__main__":
    unittest.main()

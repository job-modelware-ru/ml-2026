import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from validate_literature import AUDIT_PATH, DIRECTIONS, read_matrix, validate_literature


class LiteratureAuditTests(unittest.TestCase):
    def test_review_covers_the_verified_corpus(self):
        audit = validate_literature(write_audit=False)
        self.assertEqual(audit["status"], "passed")
        self.assertEqual(audit["sources_total"], 16)
        self.assertEqual(audit["directions_total"], 5)
        self.assertEqual(audit["citations_in_review"], 16)
        self.assertEqual(audit["publication_years"], {"first": 1997, "last": 2023})
        self.assertTrue(all(audit["checks"].values()))

    def test_matrix_has_unique_primary_source_metadata(self):
        rows = read_matrix()
        self.assertEqual({row["direction"] for row in rows}, DIRECTIONS)
        self.assertEqual(len({row["cite_key"] for row in rows}), len(rows))
        self.assertEqual(len({row["url"] for row in rows}), len(rows))
        self.assertTrue(all(row["url"].startswith("https://") for row in rows))
        self.assertTrue(all(row["source_verified"] == "true" for row in rows))
        missing_doi = {row["cite_key"] for row in rows if not row["doi"]}
        self.assertEqual(missing_doi, {"lucey_2015"})

    def test_committed_audit_matches_current_files(self):
        stored = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        current = validate_literature(write_audit=False)
        self.assertEqual(stored, current)


if __name__ == "__main__":
    unittest.main()

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.ml.exceptions import PreparationError
from app.storage import checked_file, safe_name, safe_path, sha256, staged_pdf


class StorageTests(unittest.TestCase):
    def test_name_and_path_boundaries(self):
        for value in ("../outside", "C:\\unsafe.pdf", "/absolute"):
            with self.subTest(value=value), self.assertRaises((PreparationError, ValueError)):
                safe_name(value)
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"WAYBILL_STORAGE_ROOT": temp}):
            root = Path(temp)
            for key in ("../escape", "/absolute", "safe\\escape"):
                with self.assertRaises(ValueError):
                    safe_path(key)
            source = root / "file.pdf"
            source.write_bytes(b"fixture")
            self.assertEqual(checked_file("file.pdf", sha256(source)), source)
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact_corrupt"):
                checked_file("file.pdf", "0"*64)

    def test_oversize_upload_does_not_publish_partial_file(self):
        with TemporaryDirectory() as temp, patch.dict("os.environ", {
            "WAYBILL_STORAGE_ROOT": temp, "WAYBILL_MAX_PDF_BYTES": "5", "WAYBILL_STORAGE_RESERVE_BYTES": "0"
        }):
            with self.assertRaises(PreparationError) as raised:
                with staged_pdf(io.BytesIO(b"too long")):
                    self.fail("must reject oversized upload")
            self.assertEqual(raised.exception.code, "file_size_limit")
            self.assertEqual(list((Path(temp) / "pdf").iterdir()), [])

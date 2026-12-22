import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import model_registry as registry

class RegistryTests(unittest.TestCase):
    def test_integrity_checked_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            store=Path(directory)
            info=registry.provenance()
            folder=store/registry.version(info)
            folder.mkdir()
            name=registry.key('epl','2024-2025','transfer','elo')
            artifact=folder/(name+'.joblib')
            joblib.dump({'example':1},artifact)
            manifest={'provenance':info,'models':{name:{'sha256':registry.sha(artifact)}}}
            (folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            self.assertEqual(registry.load('epl','2024-2025','transfer','elo',store),{'example':1})
            artifact.write_bytes(b'corrupted')
            with patch.object(registry.joblib,'load') as deserialize:
                with self.assertRaises(ValueError):registry.load('epl','2024-2025','transfer','elo',store)
                deserialize.assert_not_called()

    def test_version_changes_with_data_or_runtime(self):
        info=registry.provenance()
        changed=json.loads(json.dumps(info))
        changed['inputs']['data/matches.csv']='different'
        self.assertNotEqual(registry.version(info),registry.version(changed))
        changed=json.loads(json.dumps(info))
        changed['runtime']['sklearn']='different'
        self.assertNotEqual(registry.version(info),registry.version(changed))
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(registry.load('epl','2024-2025','transfer','elo',Path(directory)))

if __name__=='__main__':unittest.main()

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[2] / 'scripts/processor_bitmap/quota_preflight.py'
SPEC = importlib.util.spec_from_file_location('quota_preflight', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class QuotaPreflightTest(unittest.TestCase):
    def test_fresh_and_stale_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'quota.json'
            path.write_text(json.dumps(dict(collected_unix=100, showquota='quota evidence')))
            self.assertEqual(MODULE.read_report(path, now=200), 'quota evidence')
            for now in (99, 86501):
                with self.assertRaises(ValueError):
                    MODULE.read_report(path, now=now)

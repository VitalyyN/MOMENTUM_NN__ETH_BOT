import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model_delivery import FILE_NAMES, sync_models
from models import ExpiredModels, Models, asset_digest
from settings import MODEL_DIR, ROOT

import pandas as pd


class ModelDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.files = {name: (MODEL_DIR / name).read_bytes() for name in FILE_NAMES}
        manifest = json.loads(self.files["manifest.json"])
        self.expiry = pd.Timestamp(manifest["ModelValidUntilExclusive"])
        self.identity = asset_digest(self.files["manifest.json"])
        self.temporary = TemporaryDirectory(prefix="model-test-", dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.store = Path(self.temporary.name) / "releases"
        self.baseline = Path(self.temporary.name) / "baseline"
        self.baseline.mkdir()
        for name, raw in self.files.items():
            (self.baseline / name).write_bytes(raw)

    def release(self, files, action, month):
        return dict(files, **{"release.json": json.dumps(dict(
            Action=action, Month=month.isoformat(), BundleSHA256=asset_digest(files["manifest.json"]),
        )).encode()})

    def sync(self, files):
        with patch("model_delivery.fetch_head", return_value="verified-revision"), \
                patch("model_delivery.has_release", return_value=True), \
                patch("model_delivery.blob", side_effect=lambda repo, commit, name: files[name]):
            return sync_models(ROOT, self.store)

    def test_only_exact_expired_bundle_is_allowed_by_manual_approval(self):
        loader = Models(self.baseline)
        with self.assertRaises(ExpiredModels):
            loader.for_day(self.expiry, allow_expired="other")
        self.assertEqual(loader.for_day(self.expiry, allow_expired=self.identity).identity, self.identity)

    def test_keep_grants_one_month_and_preserves_onnx(self):
        files = self.release(self.files, "KEEP", self.expiry)
        self.assertEqual(self.sync(files)["Action"], "KEEP")
        self.assertIsNone(self.sync(files))
        loader = Models(self.baseline, self.store)
        self.assertEqual(loader.for_day(self.expiry).identity, self.identity)
        with self.assertRaises(ExpiredModels):
            loader.for_day(self.expiry + pd.offsets.MonthBegin())

    def test_complete_replacement_switches_and_damaged_snapshot_leaves_it_active(self):
        end = self.expiry + pd.offsets.MonthBegin()
        manifest = json.loads(self.files["manifest.json"])
        manifest.update(ModelAsOf=self.expiry.isoformat(), ModelValidUntilExclusive=end.isoformat())
        newer = dict(self.files, **{"manifest.json": json.dumps(manifest).encode()})
        files = self.release(newer, "REPLACE", self.expiry)
        damaged = dict(files, **{"11.onnx": b"corrupted"})
        with self.assertRaises(ValueError):
            self.sync(damaged)
        self.assertFalse((self.store / "selected.txt").exists())
        self.sync(files)
        loader = Models(self.baseline, self.store)
        self.assertEqual(loader.for_day(self.expiry, allow_expired=self.identity).start, self.expiry)

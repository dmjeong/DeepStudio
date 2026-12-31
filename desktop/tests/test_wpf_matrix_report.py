"""Protect the model ledger against partial and wrongly attributed runs."""
import json
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from wpf_matrix_report import collect, FIXTURE


class WindowsCoverage(unittest.TestCase):
    def test_missing_inference_images_runtime_and_duplicate_ids(self):
        model = {"model_id": "unit", "task": "segment"}
        data = dict(registry_model_count=1, selected=["unit"], platform="Windows-fixture")
        row = dict(**model, status="passed", fixture=FIXTURE,
                   options=dict(model_id="unit", device="cpu", input_size=64, training_mode="builtin_scratch"),
                   train=dict(status="passed", runtime={"device": "cpu"}, checkpoint_sha256="1"*64, epochs=1, best_epoch=1),
                   checkpoint_inference=dict(status="passed", images=2), onnx_inference=dict(status="passed", images=2),
                   export=dict(status="passed", graphs=1, bytes=100))
        data.update(models=[row], packages=dict(torch="test", onnxruntime="test"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def read():
                (root / "model-acceptance.json").write_text(json.dumps(data), encoding="utf-8")
                return collect(root, {"models": [model]})

            self.assertEqual(read()[0][1], "unit")
            for field, key, bad in [(row["train"]["runtime"], "device", "cuda:0"),
                                    (row["onnx_inference"], "images", 1),
                                    (row["train"], "checkpoint_sha256", None),
                                    (data, "models", [row, row]),
                                    (data, "platform", "macOS")]:
                before = field[key]
                field[key] = bad
                with self.assertRaises(ValueError):
                    read()
                field[key] = before

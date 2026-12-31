"""Cached overlays are aligned to a particular source, independent of the model and disk image."""
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tests.test_studio_bridge import connection, RemoteError
from tests.test_wpf_inference_comparison import FIRST, project, image, archive
from webapp.storage import digest


def test_cached_cam_display_and_original_identity(tmp_path):
    value = project(tmp_path, "classify", ["good", "crack"])
    source = image(Path(value.data.test_dir) / "good" / "칩.png")
    record = {"source_class": "good", "details": {"class_names": ["good", "crack"], "probabilities": [.9, .1]},
              "heatmap": {"kind": "gradcam"}}
    root = archive(value, FIRST, [source], [record])
    cache = root / "results/0.npz"
    original = np.asarray(Image.open(source)).copy()
    original[0, 0] = 9
    valid = np.ones(original.shape[:2], bool)
    valid[0] = False
    np.savez(cache, original=original, activation=np.tile(np.linspace(0., 1., 8), (6, 1)), valid_mask=valid)
    before = digest(cache)
    expected_hash = digest(source)
    source.unlink()
    query = {"project_path": value._active_filepath, "run_id": FIRST, "saved": True}
    with connection(tmp_path / "state") as call:
        row = call("inference_results", query)["results"][0]
        assert row["input_path"] == str(source) and row["input_sha256"] == expected_hash

        def show(**kwargs):
            obj = call("inference_image", {**query, "index": 0, "cam": True, **kwargs})
            assert obj["cam_available"] and obj["path"] == str(source)
            def decode(field):
                return np.asarray(Image.open(io.BytesIO(base64.b64decode(obj[field]))))
            assert np.array_equal(decode("original_png"), original)
            return decode("result_png")

        default = show()
        assert np.array_equal(default, show(cam_opacity=.5, cam_low=0, cam_high=1))
        assert np.array_equal(show(cam_opacity=0), original)
        display = show(cam_opacity=1, cam_low=.4, cam_high=.7)
        assert np.array_equal(display[0], original[0])
        assert np.array_equal(display[:, :3], original[:, :3])
        assert not np.array_equal(display[1, 3], original[1, 3])
        assert np.array_equal(display[1, 5], display[1, 7])
        for bad in ({"cam_low": .8, "cam_high": .8}, {"cam_opacity": -1}):
            with pytest.raises(RemoteError):
                show(**bad)
        assert digest(cache) == before and np.array_equal(default, show())

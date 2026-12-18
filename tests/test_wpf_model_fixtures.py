"""Acceptance data must test a new image, including for anomaly calibration."""

from pathlib import Path

from PIL import Image
import pytest

from tools.verify_wpf_models import StudioBridge, check_fixture, fill_fixture, fixture_folder, request


@pytest.mark.parametrize("task", ["classify", "detect", "segment", "anomaly"])
def test_real_model_splits_are_disjoint(tmp_path, task):
    bridge = StudioBridge(tmp_path / "bridge")
    try:
        project = request(bridge, "project_create", path=str(tmp_path / "project"), name="verify",
                          task=task, class_names=["defect"] if task == "segment" else ["normal", "defect"])["project"]
        test_images = fill_fixture(project, 64)
        assert check_fixture(project) == {"images": {"train": 4, "val": 2, "test": 2}, "unique_rgb": 8}
        assert len(test_images) == 2
        if task == "anomaly":
            from dataset.patchcore_data import discover_data

            training, validation, labels, split = discover_data(project["data"]["root"])
            assert split == "val" and sorted(labels) == [0, 1]
            assert len(training) == 4 and all(Path(image).parent.name == "good" for image in training)
            assert set(map(Path, validation)).isdisjoint(map(Path, test_images))

        # A different filename, PNG encoding and colour mode must not hide the same pixels.
        train_image = next(fixture_folder(project, "train").rglob("*.png"))
        with Image.open(train_image) as source:
            source.convert("RGBA").save(test_images[0], compress_level=0)
        with pytest.raises(ValueError, match="이미지 중복"):
            check_fixture(project)
    finally:
        bridge.close()

"""데이터셋 편집에서 이미지-정답 연결과 실패 복구를 실제 파일로 검증."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from core.dataset_editor import edit_dataset, scan_dataset
from core.project import ProjectManager


class DatasetEditorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def project(self, task="classify"):
        project = ProjectManager.create_new("sample", task, str(self.root / task), ["good", "scratch", "dent"])
        ProjectManager.save(project)
        return project

    def image(self, folder, name="a.png"):
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 14), "red").save(path)
        return path

    def test_import_reclass_move_delete_preserves_archive(self):
        p = self.project()
        source = self.image(self.root / "source")
        edit_dataset(p, "import", [str(source)], class_name="scratch")
        added = Path(p.data.train_dir) / "scratch" / source.name
        self.assertTrue(source.exists())
        self.assertEqual(scan_dataset(p)["splits"][0]["classes"]["scratch"], 1)
        edit_dataset(p, "reclass", [str(added)], class_name="dent")
        added = Path(p.data.train_dir) / "dent" / source.name
        edit_dataset(p, "move", [str(added)], target_split="val")
        moved = Path(p.data.val_dir) / "dent" / source.name
        result = edit_dataset(p, "delete", [str(moved)], split="val")
        self.assertFalse(moved.exists())
        self.assertTrue((Path(result["backup_path"]) / "manifest.json").is_file())
        self.assertTrue(source.exists())

    def test_nested_detection_reclass_only_changes_selected_class_and_moves_sidecar(self):
        p = self.project("detect")
        path = self.image(Path(p.data.train_dir) / "batch")
        label = Path(p.data.root) / "labels/train/batch/a.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("1 .5 .5 .2 .2\n0 .2 .2 .1 .1\n")
        edit_dataset(p, "reclass", [str(path)], class_name="dent", source_class="scratch")
        self.assertTrue(label.read_text().startswith("2 "))
        self.assertIn("\n0 ", label.read_text())
        edit_dataset(p, "move", [str(path)], target_split="test")
        self.assertTrue((Path(p.data.root) / "labels/test/batch/a.txt").exists())
        self.assertFalse(label.exists())
        self.assertEqual(scan_dataset(p)["splits"][2]["classes"]["dent"], 1)

    def test_import_keeps_long_extension_tiff_segmentation_mask(self):
        from dataset.spatial_data import semantic_training_pairs

        project = self.project("segment")
        dataset = self.root / "source"
        image = self.image(dataset / "images/train/batch")
        mask = dataset / "masks/train/batch/a.tiff"
        mask.parent.mkdir(parents=True)
        pixels = np.zeros((14, 20), dtype=np.uint8)
        pixels[2:5, 4:9] = 1
        pixels[0, 0] = 255
        Image.fromarray(pixels).save(mask)

        edit_dataset(project, "import", [image], target_split="val")
        mask_root = Path(project.data.root) / "masks/val"
        pairs, unlabeled = semantic_training_pairs(project.data.val_dir, mask_root)
        self.assertEqual(unlabeled, [])
        self.assertEqual(pairs, [(str(Path(project.data.val_dir) / image.name), str(mask_root / mask.name))])
        self.assertEqual((mask_root / mask.name).read_bytes(), mask.read_bytes())

    def test_ambiguous_segmentation_mask_rolls_back_entire_import(self):
        project = self.project("segment")
        source = self.root / "source"
        images = [self.image(source / "images/train", name) for name in ("first.png", "second.png")]
        masks = source / "masks/train"
        masks.mkdir(parents=True)
        for name in ("first.tif", "second.tiff", "second.png"):
            Image.new("L", (20, 14), 1).save(masks / name)

        with self.assertRaisesRegex(ValueError, "마스크가 여러 개"):
            edit_dataset(project, "import", images)
        self.assertFalse(list(Path(project.data.train_dir).iterdir()))
        self.assertFalse(list((Path(project.data.root) / "masks/train").iterdir()))
        self.assertEqual(len(list(masks.iterdir())), 3)

    def test_rename_removes_old_class_directory_and_does_not_change_class_index(self):
        p = self.project()
        image = self.image(Path(p.data.train_dir) / "scratch" / "nested")
        edit_dataset(p, "rename_class", source_class="scratch", new_name="mark")
        self.assertFalse((Path(p.data.train_dir) / "scratch").exists())
        self.assertTrue((Path(p.data.train_dir) / "mark/nested" / image.name).is_file())
        self.assertEqual(p.data.class_names, ["good", "mark", "dent"])

    def test_collision_rolls_back_entire_batch(self):
        p = self.project()
        one = self.image(self.root / "input", "one.png")
        two = self.image(self.root / "input", "two.png")
        occupied = self.image(Path(p.data.train_dir) / "good", "two.png")
        before = Path(ProjectManager.get_active_filepath(p)).read_bytes()
        with self.assertRaises(FileExistsError):
            edit_dataset(p, "import", [str(one), str(two)], class_name="good")
        self.assertFalse((occupied.parent / "one.png").exists())
        self.assertTrue(occupied.exists())
        self.assertEqual(Path(ProjectManager.get_active_filepath(p)).read_bytes(), before)

    def test_invalid_annotation_restores_original_and_project(self):
        p = self.project("detect")
        path = self.image(p.data.train_dir)
        label = Path(p.data.root) / "labels/train/a.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 .5 .5 .2 .2\n")
        before = label.read_bytes()
        with self.assertRaises(ValueError):
            edit_dataset(p, "annotations", [str(path)], annotations=[{"class_id": 99, "coordinates": [.5, .5, .2, .2]}])
        self.assertEqual(label.read_bytes(), before)

    def test_mask_mapping_preserves_unselected_and_ignore_pixels(self):
        p = self.project("segment")
        path = self.image(p.data.train_dir)
        label = Path(p.data.root) / "masks/train/a.png"
        label.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.array([[0, 1, 2, 255]], dtype=np.uint8)).save(label)
        edit_dataset(p, "reclass", [str(path)], source_class="scratch", class_name="dent")
        with Image.open(label) as mask:
            np.testing.assert_array_equal(np.array(mask), [[0, 2, 2, 255]])

    def test_explorer_batch_preserves_mask_objects_and_rolls_back_locked_file(self):
        from core.mask_annotations import MaskDocument, load_mask_document
        from studio_bridge.annotations import list_images

        project = self.project("segment")
        paths = [self.image(project.data.train_dir, name) for name in ("a.png", "b.png")]
        masks = [Path(project.data.root) / "masks" / "train" / path.name for path in paths]
        masks[0].parent.mkdir(parents=True, exist_ok=True)

        def write(path, locked):
            shape = {"kind": "polygon", "class_id": 1, "object_id": "chip",
                     "points": [.2, .2, .8, .2, .8, .8, .2, .8]}
            document = MaskDocument(20, 14, 3, shapes=[shape], objects={"chip": {"locked": locked, "hidden": True}})
            path.write_bytes(document.encode())

        write(masks[0], False)
        write(masks[1], True)
        before = [path.read_bytes() for path in masks]
        with self.assertRaisesRegex(ValueError, "잠긴"):
            edit_dataset(project, "reclass", list(map(str, paths)), source_class="scratch", class_name="dent")
        self.assertEqual([path.read_bytes() for path in masks], before)
        write(masks[1], False)
        edit_dataset(project, "reclass", list(map(str, paths)), source_class="scratch", class_name="dent")
        for path in paths:
            document = load_mask_document(project, str(path), "train")
            self.assertEqual(document.shapes[0]["object_id"], "chip")
            self.assertTrue(document.objects["chip"]["hidden"])
            self.assertEqual(set(np.unique(document.render())), {0, 2})
        for previous, current in (("train", "val"), ("val", "test"), ("test", "train")):
            edit_dataset(project, "move", list(map(str, paths)), split=previous, target_split=current)
            self.assertEqual(list_images(project, previous, 0, 200)["total"], 0)
            items = list_images(project, current, 0, 200)["images"]
            self.assertEqual([item["region_classes"] for item in items], [["dent"], ["dent"]])
            paths = [Path(item["path"]) for item in items]
            for path, item in zip(paths, items):
                self.assertEqual(item["size"], path.stat().st_size)
                self.assertEqual(item["modified_ms"], path.stat().st_mtime_ns // 1_000_000)
                if os.name == "nt" or hasattr(path.stat(), "st_birthtime"):
                    self.assertGreater(item["created_ms"], 0)

    def test_explorer_reclass_saved_raster_only(self):
        from core.mask_annotations import MaskDocument, load_mask_document

        project = self.project("segment")
        path = self.image(project.data.train_dir)
        mask = Path(project.data.root) / "masks/train/a.png"
        mask.parent.mkdir(parents=True, exist_ok=True)
        source = np.zeros((14, 20), np.uint8)
        source[0, :3] = [1, 2, 255]
        mask.write_bytes(MaskDocument(20, 14, 3, base=source).encode())
        edit_dataset(project, "reclass", [str(path)], source_class="scratch", class_name="dent")
        saved = load_mask_document(project, str(path), "train")
        np.testing.assert_array_equal(saved.render()[0, :3], [2, 2, 255])

    def test_explorer_classification_moves_multiple_files_and_reports_new_class(self):
        from studio_bridge.annotations import list_images

        project = self.project()
        paths = [self.image(Path(project.data.train_dir) / "scratch", name) for name in ("a.png", "b.png")]
        edit_dataset(project, "reclass", list(map(str, paths)), class_name="dent")
        rows = list_images(project, "train", 0, 200)["images"]
        self.assertEqual([row["class_name"] for row in rows], ["dent", "dent"])
        self.assertTrue(all(Path(row["path"]).is_file() for row in rows))
        self.assertTrue(all(not path.exists() for path in paths))

    def test_segmentation_reclass_without_matching_region_is_rejected(self):
        p = self.project("segment")
        path = self.image(p.data.train_dir)
        with self.assertRaisesRegex(ValueError, "라벨이 없습니다"):
            edit_dataset(p, "reclass", [str(path)], source_class="scratch", class_name="dent")

    def test_segmentation_background_cannot_be_reclassified(self):
        p = self.project("segment")
        path = self.image(p.data.train_dir)
        with self.assertRaisesRegex(ValueError, "배경으로 예약"):
            edit_dataset(p, "reclass", [str(path)], source_class="good", class_name="scratch")

    def test_project_save_failure_restores_files_and_class_names(self):
        p = self.project()
        image = self.image(Path(p.data.train_dir) / "scratch")
        with patch.object(ProjectManager, "save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                edit_dataset(p, "rename_class", source_class="scratch", new_name="mark")
        self.assertTrue(image.exists())
        self.assertEqual(p.data.class_names, ["good", "scratch", "dent"])
        self.assertFalse((Path(p.data.train_dir) / "mark").exists())

    def test_outside_dataset_and_shared_stem_rejected(self):
        p = self.project("detect")
        outside = self.image(self.root / "outside")
        with self.assertRaises(ValueError):
            edit_dataset(p, "delete", [str(outside)])
        self.image(p.data.train_dir, "a.jpg")
        with self.assertRaises(FileExistsError):
            edit_dataset(p, "import", [str(outside)])


if __name__ == "__main__":
    unittest.main()

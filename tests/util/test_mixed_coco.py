import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from roboflow.core.workspace import Workspace
from roboflow.util.folderparser import parsefolder


class TestMixedCoco(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.project = Mock(type="object-detection", id="offline/test")
        self.workspace = object.__new__(Workspace)
        self.workspace._get_or_create_project = Mock(return_value=(self.project, False))

    def test_shared_manifests_and_separate_pair_reach_upload(self):
        source = Path(__file__).parents[1] / "datasets" / "sharks-tiny-coco"
        shutil.copytree(source, self.root, dirs_exist_ok=True)
        (self.root / "extra.jpg").touch()
        (self.root / "extra.txt").write_text("0 0.5 0.5 0.2 0.2")
        (self.root / "background.jpg").touch()
        self.project.upload_image.side_effect = lambda image_path, **_: (
            {"id": Path(image_path).name, "success": True},
            0.1,
            0,
        )
        self.project.save_annotation.return_value = ({"success": True}, 0.1, 0)

        self.workspace.upload_dataset(str(self.root), "test", num_workers=1)

        saves = self.project.save_annotation.call_args_list
        self.assertEqual(self.project.upload_image.call_count, 12)
        self.assertEqual(len(saves), 11)
        labels = {call.kwargs["image_id"]: call.kwargs["annotation_path"] for call in saves}
        self.assertEqual(Path(labels.pop("extra.jpg")), self.root / "extra.txt")
        for path in source.glob("*/*.json"):
            doc = json.loads(path.read_text())
            for image in doc["images"]:
                result = json.loads(labels.pop(image["file_name"])["rawText"])
                self.assertEqual(result["images"], [image])
                self.assertEqual(result["annotations"], [a for a in doc["annotations"] if a["image_id"] == image["id"]])
        self.assertFalse(labels)

    def test_split_local_reference_does_not_borrow_labels(self):
        for split in ("train", "valid"):
            (self.root / split).mkdir()
            (self.root / split / "same.jpg").touch()
        (self.root / "train/same.json").write_text('{"custom":true}')
        (self.root / "valid/data.json").write_text(
            '{"images":[{"file_name":"same.jpg","id":4}],"annotations":[],"categories":[]}'
        )
        labels = {i["split"]: i["annotationfile"] for i in parsefolder(str(self.root))["images"]}
        self.assertEqual(labels["train"]["file"], "/train/same.json")
        self.assertEqual(json.loads(labels["valid"]["rawText"])["images"][0]["id"], 4)

    def test_conflicting_sources_stop_before_upload(self):
        (self.root / "frame.jpg").touch()
        (self.root / "frame.txt").touch()
        (self.root / "dataset.json").write_text(
            '{"images":[{"file_name":"frame.jpg","id":1}],"annotations":[],"categories":[]}'
        )
        with self.assertRaisesRegex(ValueError, "frame.jpg"):
            self.workspace.upload_dataset(str(self.root), "test")
        self.project.upload_image.assert_not_called()

    def test_flattened_image_with_unrelated_files(self):
        (self.root / "Frame.jpg").touch()
        (self.root / "other.jpg").touch()
        (self.root / "other.txt").touch()
        (self.root / "notes.json").write_text("not JSON")
        (self.root / "dataset.json").write_text(
            '{"images":[{"file_name":"old/Frame","id":1}],"annotations":[],"categories":[]}'
        )
        images = {i["name"]: i["annotationfile"] for i in parsefolder(str(self.root))["images"]}
        self.assertEqual(json.loads(images["Frame.jpg"]["rawText"])["images"][0]["file_name"], "old/Frame")
        self.assertEqual(images["other.jpg"]["file"], "/other.txt")

    def test_reused_id_cannot_attach_the_same_boxes_to_two_images(self):
        for name in ("a.jpg", "b.jpg", "other.jpg", "other.txt"):
            (self.root / name).touch()
        (self.root / "data.json").write_text(
            '{"images":[{"file_name":"a.jpg","id":1},{"file_name":"b.jpg","id":1}],"annotations":[],"categories":[]}'
        )
        with self.assertRaisesRegex(ValueError, "Duplicate image ID"):
            parsefolder(str(self.root))

    def test_manifest_name_is_not_a_sidecar(self):
        for name in ("source.jpg", "frame.jpg", "other.jpg", "other.txt"):
            (self.root / name).touch()
        (self.root / "source.json").write_text(
            '{"images":[{"file_name":"frame","id":1}],"annotations":[],"categories":[]}'
        )
        images = {i["name"]: i.get("annotationfile") for i in parsefolder(str(self.root))["images"]}
        self.assertIsNone(images["source.jpg"])
        self.assertEqual(json.loads(images["frame.jpg"]["rawText"])["images"][0]["id"], 1)

    def test_same_stem_manifest_cannot_hide_conflicting_sidecar(self):
        for name in ("frame.jpg", "frame.txt"):
            (self.root / name).touch()
        (self.root / "frame.json").write_text(
            '{"images":[{"file_name":"frame.jpg","id":1}],"annotations":[],"categories":[]}'
        )
        with self.assertRaisesRegex(ValueError, "frame.jpg"):
            parsefolder(str(self.root))

    def test_non_coco_metadata_is_not_required_for_sidecars(self):
        (self.root / "a.jpg").touch()
        (self.root / "a.txt").touch()
        (self.root / "notes.json").write_text('{"images":["placeholder"],"annotations":[]}')
        self.assertEqual(parsefolder(str(self.root))["images"][0]["annotationfile"]["file"], "/a.txt")

    def test_extensionless_paths_are_resolved_before_conflict_check(self):
        (self.root / "train").mkdir()
        (self.root / "train/Frame.jpg").touch()
        (self.root / "valid").mkdir()
        (self.root / "valid/frame.jpg").touch()
        (self.root / "other.jpg").touch()
        (self.root / "other.txt").touch()
        (self.root / "data.json").write_text(
            '{"images":[{"file_name":"train/frame","id":1}],"annotations":[],"categories":[]}'
        )
        images = {i["file"]: i.get("annotationfile") for i in parsefolder(str(self.root))["images"]}
        self.assertIsNone(images["/valid/frame.jpg"])
        self.assertEqual(json.loads(images["/train/Frame.jpg"]["rawText"])["images"][0]["id"], 1)
        (self.root / "train/Frame.txt").touch()
        with self.assertRaisesRegex(ValueError, "Frame.jpg"):
            parsefolder(str(self.root))

    def test_ambiguous_stem_does_not_select_an_extension(self):
        for name in ("a.jpg", "a.png", "other.jpg", "other.txt"):
            (self.root / name).touch()
        (self.root / "data.json").write_text('{"images":[{"file_name":"a","id":1}],"annotations":[],"categories":[]}')
        with self.assertRaisesRegex(ValueError, "Ambiguous image"):
            parsefolder(str(self.root))

    def test_unique_flattened_image_below_root_and_missing_split(self):
        for directory in ("images", "valid"):
            (self.root / directory).mkdir()
        for name in ("images/frame.jpg", "valid/negative.jpg", "other.jpg", "other.txt"):
            (self.root / name).touch()
        (self.root / "data.json").write_text(
            '{"images":[{"file_name":"old/frame.jpg","id":1},{"file_name":"train/negative.jpg","id":2}],'
            '"annotations":[],"categories":[]}'
        )
        images = {i["name"]: i.get("annotationfile") for i in parsefolder(str(self.root))["images"]}
        self.assertIsNone(images["negative.jpg"])
        self.assertEqual(json.loads(images["frame.jpg"]["rawText"])["images"][0]["id"], 1)

    def test_direct_sidecar_cannot_choose_between_extensions(self):
        for name in ("frame.jpg", "frame.png", "frame.txt"):
            (self.root / name).touch()
        (self.root / "data.json").write_text(
            '{"images":[{"file_name":"frame.jpg","id":1}],"annotations":[],"categories":[]}'
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous sidecar"):
            parsefolder(str(self.root))

    def test_mirrored_sidecar_cannot_choose_between_extensions(self):
        (self.root / "images").mkdir()
        (self.root / "labels").mkdir()
        for name in ("images/frame.jpg", "images/frame.png", "labels/frame.txt", "other.jpg"):
            (self.root / name).touch()
        (self.root / "data.json").write_text(
            '{"images":[{"file_name":"other.jpg","id":1}],"annotations":[],"categories":[]}'
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous sidecar"):
            parsefolder(str(self.root))

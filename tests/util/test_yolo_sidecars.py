import shutil
import tempfile
import unittest
from pathlib import Path

from roboflow.util.folderparser import parsefolder


class TestYoloSidecars(unittest.TestCase):
    def test_mixed_layout_keeps_all_label_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            shutil.copytree(Path(__file__).parents[1] / "datasets" / "sharks-tiny-yolov9", root)
            label = next((root / "test/labels").glob("*.txt"))
            label.rename(root / "test/images" / label.name)

            images = parsefolder(str(root))["images"]
            self.assertEqual(len(images), 10)
            for image in images:
                with self.subTest(image=image["file"]):
                    expected = Path(image["file"]).with_suffix(".txt").as_posix()
                    if image["split"] != "test":
                        expected = expected.replace("/images/", "/labels/")
                    self.assertEqual(image["annotationfile"]["file"], expected)
                    self.assertEqual(image["annotationfile"]["labelmap"], {0: "fish", 1: "primary", 2: "shark"})

    def test_exact_match_wins_and_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "train/images/a.jpg",
                "train/images/a.txt",
                "train/labels/a.txt",
                "train/images/b.jpg",
                "train/labels/b.txt",
                "train/images/c.jpg",
                "train/c.jpg",
                "train/c.txt",
                "valid/images/a.jpg",
                "train/images/e.jpg",
                "train/images/e.png",
                "train/labels/e.txt",
                "train/images_extra/d.jpg",
                "train/labels_extra/d.txt",
            ):
                path = Path(tmp, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            images = {i["file"]: i.get("annotationfile") for i in parsefolder(tmp)["images"]}
            self.assertEqual(images["/train/images/a.jpg"]["file"], "/train/images/a.txt")
            self.assertEqual(images["/train/images/b.jpg"]["file"], "/train/labels/b.txt")
            self.assertEqual(images["/train/c.jpg"]["file"], "/train/c.txt")
            self.assertIsNone(images["/train/images/c.jpg"])
            self.assertIsNone(images["/valid/images/a.jpg"])
            self.assertIsNone(images["/train/images_extra/d.jpg"])
            self.assertIsNone(images["/train/images/e.jpg"])
            self.assertIsNone(images["/train/images/e.png"])

    def test_nested_labels_directory_requires_a_unique_mirror(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "a.jpg",
                "a.txt",
                "labels/batch/labels/b.txt",
                "labels/batch/images/b.jpg",
                "labels/batch/labels/c.txt",
                "labels/batch/images/c.jpg",
                "images/batch/labels/c.jpg",
            ):
                path = Path(tmp, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            images = {i["file"]: i.get("annotationfile") for i in parsefolder(tmp)["images"]}
            self.assertEqual(images["/labels/batch/images/b.jpg"]["file"], "/labels/batch/labels/b.txt")
            self.assertIsNone(images["/labels/batch/images/c.jpg"])
            self.assertIsNone(images["/images/batch/labels/c.jpg"])

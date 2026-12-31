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

    def test_mirror_keeps_names_and_nested_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            stems = ("images_021", "labels_021", "images", "labels", "42", "images/42", "labels/42")
            for stem in stems:
                for directory, extension in (("Images", "jpg"), ("LABELS", "txt")):
                    path = Path(tmp, "train", directory, f"{stem}.{extension}")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()

            images = parsefolder(tmp)["images"]
            self.assertEqual(
                {i["file"]: i["annotationfile"]["file"] for i in images},
                {f"/train/Images/{stem}.jpg": f"/train/LABELS/{stem}.txt" for stem in stems},
            )

    def test_mirror_does_not_label_an_unrelated_background_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("images/images_021.jpg", "images/labels_021.jpg", "labels/images_021.txt"):
                path = Path(tmp, name)
                path.parent.mkdir(exist_ok=True)
                path.touch()

            images = {i["file"]: i.get("annotationfile") for i in parsefolder(tmp)["images"]}
            self.assertEqual(images["/images/images_021.jpg"]["file"], "/labels/images_021.txt")
            self.assertIsNone(images["/images/labels_021.jpg"])

    def test_mirror_wins_over_a_flat_path_and_ambiguous_mirrors_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "a.jpg",
                "images/a.jpg",
                "labels/a.txt",
                "images/b.jpg",
                "images/b.png",
                "labels/b.txt",
                "images/labels/c.jpg",
                "labels/images/c.jpg",
                "labels/labels/c.txt",
                "images/d.jpg",
                "d.txt",
                "images/images_extra/e.jpg",
                "labels/labels_extra/e.txt",
            ):
                path = Path(tmp, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            images = parsefolder(tmp)["images"]
            self.assertEqual(
                {i["file"]: i["annotationfile"]["file"] for i in images if "annotationfile" in i},
                {"/images/a.jpg": "/labels/a.txt", "/images/d.jpg": "/d.txt"},
            )

    def test_one_sided_layout_preserves_a_shared_parent_named_images_or_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = {
                "/images/train/images/a.jpg": "/images/train/a.txt",
                "/labels/train/b.jpg": "/labels/train/labels/b.txt",
            }
            for name in (*pairs, *pairs.values()):
                path = Path(tmp, name.lstrip("/"))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            images = parsefolder(tmp)["images"]
            self.assertEqual({i["file"]: i["annotationfile"]["file"] for i in images}, pairs)

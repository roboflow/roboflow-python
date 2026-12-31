import tempfile
import unittest
from pathlib import Path

import yaml

from roboflow.util import image_utils
from roboflow.util.folderparser import parsefolder
from roboflow.util.image_utils import load_labelmap


class TestLabelmapKeys(unittest.TestCase):
    def test_rejects_duplicate_keys_before_or_after_integer_conversion(self):
        for content in (
            "names: {2: shark, 2: fish}",
            "names: {2: shark, 2: fish}\n!!null names: {9: other}",
            'names: {2: shark, "2": fish}',
            'names: {"02": shark, "2": fish}',
            "names: [shark]\nnames: [fish]",
            "names: {2: shark, 0x2: fish}",
            "classes: &classes {2: shark, 2: fish}\nnames: *classes",
            "classes: &classes {2: shark, 2: fish}\nnames: {<<: *classes}",
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, "data.yml")
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, r"data.yml.*(names|2)"):
                    load_labelmap(str(path))

    def test_keeps_supported_layouts_and_yaml_merge_precedence(self):
        for content in (
            "names: [fish, shark]",
            "names: {0: fish, 1: shark}\n!!null names: [other]",
            "!!value names: [fish, shark]",
            "base: &base {names: {2: shark, 2: fish}}\n<<: *base\nnames: [fish, shark]",
            'names: {"0": fish, 1: shark}',
            "base: &base {0: fish, 1: old}\nnames: {<<: *base, 1: shark}",
            "extra: {1: a, 1: b}\nnames: [fish, shark]",
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, "data.yaml")
                path.write_text(content)
                self.assertEqual(load_labelmap(str(path)), {0: "fish", 1: "shark"})
        self.assertEqual(yaml.safe_load("a: 1\na: 2"), {"a": 2})

    def test_folder_does_not_silently_drop_an_ambiguous_labelmap(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.jpg").touch()
            Path(tmp, "a.txt").write_text("2 0.5 0.5 0.1 0.1\n")
            path = Path(tmp, "data.yaml")
            path.write_text("names: {2: shark, 2: fish}")
            with self.assertRaisesRegex(ValueError, "data.yaml"):
                parsefolder(tmp)
            path.write_text("names: {2: shark}")
            Path(tmp, "meta").mkdir()
            Path(tmp, "meta", "other.yaml").write_text("names: {2: old, 2: new}")
            Path(tmp, "unrelated.yml").write_text("not: [yaml")
            Path(tmp, "z-settings.yaml").write_text("names: {network: old, network: new}")
            Path(tmp, "z-broken.yaml").write_text("names: {2: a, 2: b}\nbroken: !invalid 1")
            self.assertEqual(parsefolder(tmp)["images"][0]["annotationfile"]["labelmap"], {2: "shark"})

    def test_conflicting_maps_cannot_be_selected_by_filename(self):
        for names, other, content in (
            ("[fish, shark]", "backup.yaml", "names: [shark, fish]"),
            ("[fish, shark]", "z-backup.yml", "names: [shark, fish]"),
            ("[fish, shark]", "classes.labels", "fish\n"),
            ("[yes, shark]", "z-backup.yml", "names: [1, shark]"),
        ):
            with self.subTest(other=other, content=content), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "train").mkdir()
                (root / "train/a.jpg").touch()
                (root / "train/a.txt").write_text("1 0.5 0.5 0.1 0.1\n")
                (root / "data.yaml").write_text(f"names: {names}")
                (root / other).write_text(content)
                with self.assertRaises(image_utils.AmbiguousLabelMapError) as error:
                    parsefolder(tmp)
                self.assertIn("data.yaml", str(error.exception))
                self.assertIn(other, str(error.exception))

    def test_second_map_cannot_hide_duplicate_class_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jpg").touch()
            (root / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            (root / "data.yaml").write_text("names: {0: fish, 0: shark}")
            (root / "z-backup.yaml").write_text("names: [fish]")
            with self.assertRaisesRegex(image_utils.AmbiguousLabelMapError, "data.yaml"):
                parsefolder(tmp)

    def test_only_checks_maps_used_by_matched_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.yaml").write_text("names: [old]")
            (root / "backup.yml").write_text("names: [other]")
            (root / "unmatched.txt").touch()
            (root / "images").mkdir()
            (root / "images/a.jpg").touch()
            labels = root / "labels"
            labels.mkdir()
            (labels / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            (labels / "classes.labels").write_text("fish\nshark\n")
            (labels / "data.yml").write_text('names: {1: shark, "0": fish}')
            (labels / "backup.yaml").write_text("names: [fish, shark]")
            annotation = parsefolder(tmp)["images"][0]["annotationfile"]
            self.assertEqual(annotation["labelmap"], {0: "fish", 1: "shark"})

    def test_unusable_yaml_does_not_compete_with_a_class_map(self):
        for content in ("names: testing", "names: [2020-01-01]"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "a.jpg").touch()
                (root / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
                (root / "data.yaml").write_text("names: [fish]")
                (root / "settings.yml").write_text(content)
                self.assertEqual(parsefolder(tmp)["images"][0]["annotationfile"]["labelmap"], {0: "fish"})

    def test_no_uploadable_map_among_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jpg").touch()
            (root / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            (root / "data.yaml").write_text("names: [2020-01-01]")
            (root / "backup.yml").write_text("names: [2020-01-02]")
            with self.assertRaisesRegex(ValueError, "No JSON-compatible label map"):
                parsefolder(tmp)

    def test_unusable_local_maps_do_not_hide_the_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.yaml").write_text("names: [fish]")
            local = root / "train"
            local.mkdir()
            (local / "a.jpg").touch()
            (local / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            for filename, content in (
                ("settings.yml", "names: [2020-01-01]"),
                ("dates.yml", "names: [2020-01-02]"),
                ("config.yml", "names: 1\nnames: 2"),
            ):
                with self.subTest(filename=filename):
                    (local / filename).write_text(content)
                    self.assertEqual(parsefolder(tmp)["images"][0]["annotationfile"]["labelmap"], {0: "fish"})

import tempfile
import unittest
from pathlib import Path

import yaml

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

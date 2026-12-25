import unittest
from importlib import import_module

from roboflow.util.versions import (
    get_model_format,
    get_wrong_dependencies_versions,
    warn_for_wrong_dependencies_versions,
)


class TestVersions(unittest.TestCase):
    def test_wrong_dependencies_versions(self):
        module_path = "tests.util.dummy_module"
        module_version = import_module(module_path).__version__
        tests = [
            ("tests.util.dummy_module", "==", module_version),
            ("tests.util.dummy_module", "<=", "0.2.0"),
            ("tests.util.dummy_module", "<=", "1.0.0"),
            ("tests.util.dummy_module", ">=", "0.1.0"),
            ("tests.util.dummy_module", ">=", "0.6.0"),
            ("tests.util.dummy_module", ">=", "0.1.34"),
        ]
        # true if dep is correc
        expected_results = [True, False, True, True, False, True]

        for test, expected_result in zip(tests, expected_results):
            wrong_dependencies_versions = get_wrong_dependencies_versions([test])
            is_correct_dep = len(wrong_dependencies_versions) == 0
            self.assertEqual(is_correct_dep, expected_result)

    def test_decorator_returns_the_wrapped_function_result(self):
        @warn_for_wrong_dependencies_versions([("tests.util.dummy_module", ">=", "0.1.0")])
        def add(a, b=1):
            """Add two numbers."""
            return a + b

        self.assertEqual(add(2, b=3), 5)
        self.assertEqual(add.__name__, "add")
        self.assertEqual(add.__doc__, "Add two numbers.")


class TestGetModelFormat(unittest.TestCase):
    def test_get_model_format_with_various_ids(self):
        cases = [
            ("yolov5v2s", "yolov5pytorch"),
            ("yolov11n", "yolov5pytorch"),
            ("rf-detr-nas-parent", "coco"),
            ("rfdetr-nano", "coco"),
            ("vit-base-patch16-224-in21k", "folder"),
            ("resnet14", "folder"),
            ("resenet38", "yolov5pytorch"),
            ("invlid-type", "yolov5pytorch"),
            ("cosmos3-edge", "video-coco"),
        ]

        for model_type, expected_format in cases:
            with self.subTest(model_type=model_type):
                self.assertEqual(get_model_format(model_type), expected_format)

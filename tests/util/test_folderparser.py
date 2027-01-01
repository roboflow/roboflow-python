import contextlib
import io
import json
import os
import tempfile
import unittest
from os.path import abspath, dirname
from pathlib import Path

from roboflow.util import folderparser

thisdir = dirname(abspath(__file__))


class TestFolderParser(unittest.TestCase):
    def test_parse_coco_with_optional_metadata(self):
        image = {"id": 1, "file_name": "image.jpg", "width": 10, "height": 10}
        annotation = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 2, 2], "area": 4, "iscrowd": 0}
        categories = [{"id": 1, "name": "cat"}]
        for metadata in (
            {},
            {"info": {"description": "example"}},
            {"licenses": [{"id": 1, "name": "example"}]},
            {"info": {"description": "example"}, "licenses": [{"id": 1, "name": "example"}]},
        ):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as tmpdir:
                open(os.path.join(tmpdir, "image.jpg"), "wb").close()
                document = dict(metadata, images=[image], annotations=[annotation], categories=categories)
                with open(os.path.join(tmpdir, "_annotations.coco.json"), "w") as f:
                    json.dump(document, f)

                parsed = folderparser.parsefolder(tmpdir)

                result = json.loads(parsed["images"][0]["annotationfile"]["rawText"])
                self.assertEqual(result["images"], [image])
                self.assertEqual(result["annotations"], [annotation])
                self.assertEqual(result["categories"], categories)
                self.assertEqual(result["info"], metadata.get("info", {}))
                self.assertEqual(result["licenses"], metadata.get("licenses", []))

    def test_split_annotations_match_images_in_their_own_directory(self):
        for filename, annotation, expected in (
            ("_classes.csv", "filename,cat,dog\nframe.jpg,{flags}\n", "labels"),
            (
                "_annotations.csv",
                "filename,width,height,class,xmin,ymin,xmax,ymax\nframe.jpg,20,20,{label},1,2,3,4\n",
                "csv",
            ),
            (
                "_annotations.createml.json",
                '[{{"image":"frame.jpg","annotations":[{{"label":"{label}"}}]}}]',
                "createml",
            ),
            ("_annotations.jsonl", '{{"image":"frame.jpg","suffix":"{label}"}}\n', "jsonl"),
        ):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for split, label, flags in (("train", "cat", "1,0"), ("valid", "dog", "0,1")):
                    directory = root / split
                    directory.mkdir()
                    (directory / "frame.jpg").touch()
                    (directory / filename).write_text(annotation.format(label=label, flags=flags))
                for image in folderparser.parsefolder(folder)["images"]:
                    label = {"train": "cat", "valid": "dog"}[image["split"]]
                    payload = image["annotationfile"]
                    if expected == "labels":
                        self.assertEqual(payload["labels"], [label])
                    elif expected == "csv":
                        self.assertEqual(payload["rawText"], annotation.format(label=label))
                    elif expected == "createml":
                        self.assertEqual(json.loads(payload["rawText"])[0]["annotations"], [{"label": label}])
                    else:
                        self.assertEqual(json.loads(payload["rawText"])["suffix"], label)

    def test_partial_split_does_not_borrow_the_other_splits_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "images" / "frame.jpg").touch()
            (root / "train" / "_classes.csv").write_text("filename,cat\nframe.jpg,1\n")
            images = {i["split"]: i for i in folderparser.parsefolder(folder)["images"]}
            self.assertEqual(images["train"]["annotationfile"]["labels"], ["cat"])
            self.assertNotIn("annotationfile", images["valid"])

    def test_explicit_paths_and_unique_basename_from_a_separate_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid"):
                (root / split).mkdir()
                (root / split / "frame.jpg").touch()
            (root / "valid" / "other.jpg").touch()
            (root / "annotations").mkdir()
            (root / "annotations" / "_classes.csv").write_text(
                "filename,cat,dog\ntrain/frame.jpg,1,0\nvalid\\frame.jpg,0,1\nother.jpg,1,1\n"
            )
            images = {i["file"]: i["annotationfile"]["labels"] for i in folderparser.parsefolder(folder)["images"]}
            self.assertEqual(
                images, {"/train/frame.jpg": ["cat"], "/valid/frame.jpg": ["dog"], "/valid/other.jpg": ["cat", "dog"]}
            )

    def test_split_csv_matches_a_unique_image_outside_its_directory(self):
        for manifest_dir, image_dir in (
            ("annotations/train", "images/train"),
            ("train", "images"),
            ("labels/val", "images/validation"),
        ):
            with self.subTest(manifest_dir=manifest_dir), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / manifest_dir).mkdir(parents=True)
                (root / image_dir).mkdir(parents=True)
                (root / image_dir / "a.jpg").touch()
                csv = "filename,width,height,class,xmin,ymin,xmax,ymax\na.jpg,20,20,cat,1,2,3,4\n"
                (root / manifest_dir / "_annotations.csv").write_text(csv)

                [image] = folderparser.parsefolder(folder)["images"]

                self.assertEqual(image["annotationfile"]["rawText"], csv)

    def test_mirrored_split_directories_do_not_share_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split, label in (("train", "cat"), ("valid", "dog")):
                (root / "images" / split).mkdir(parents=True)
                (root / "images" / split / "a.jpg").touch()
                (root / "labels" / split).mkdir(parents=True)
                (root / "labels" / split / "_classes.csv").write_text(f"filename,{label}\na.jpg,1\n")

            images = folderparser.parsefolder(folder)["images"]

            self.assertEqual(
                {i["file"]: i["annotationfile"]["labels"] for i in images},
                {"/images/train/a.jpg": ["cat"], "/images/valid/a.jpg": ["dog"]},
            )

    def test_ambiguous_basename_in_shared_manifest_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid"):
                (root / split).mkdir()
                (root / split / "frame.jpg").touch()
            (root / "_classes.csv").write_text("filename,cat\nframe.jpg,1\n")
            with self.assertRaisesRegex(ValueError, r"frame\.jpg.*_classes\.csv.*/train/frame\.jpg.*/valid/frame\.jpg"):
                folderparser.parsefolder(folder)

    def test_multiple_manifests_with_equal_priority_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            train = Path(folder) / "train"
            train.mkdir()
            (train / "a.jpg").touch()
            (train / "_annotations.csv").write_text(
                "filename,width,height,class,xmin,ymin,xmax,ymax\na.jpg,20,20,cat,1,2,3,4\n"
            )
            (train / "labels.json").write_text('[{"image":"a.jpg","annotations":[{"label":"dog"}]}]')

            with self.assertRaisesRegex(ValueError, r"Ambiguous annotations for /train/a.jpg"):
                folderparser.parsefolder(folder)

    def test_split_names_in_csv_filenames_do_not_disambiguate_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "labels").mkdir()
            for split in ("train", "valid"):
                (root / "images" / split).mkdir(parents=True)
                (root / "images" / split / "a.jpg").touch()
                (root / "labels" / f"{split}.csv").write_text(
                    "filename,width,height,class,xmin,ymin,xmax,ymax\na.jpg,20,20,cat,1,2,3,4\n"
                )

            with self.assertRaisesRegex(ValueError, "Ambiguous image"):
                folderparser.parsefolder(folder)

    def test_missing_file_in_split_does_not_match_another_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train" / "annotations").mkdir(parents=True)
            (root / "valid").mkdir()
            (root / "valid" / "frame.jpg").touch()
            manifest = root / "train" / "annotations" / "_classes.csv"
            for reference in ("frame.jpg", "./valid/frame.jpg"):
                with self.subTest(reference=reference):
                    manifest.write_text(f"filename,cat\n{reference},1\n")
                    [image] = folderparser.parsefolder(folder)["images"]
                    self.assertNotIn("annotationfile", image)
                    [image] = folderparser.parsefolder(folder, is_classification=True)["images"]
                    self.assertNotIn("annotationfile", image)

    def test_explicit_coco_path_precedes_unscoped_csv_basename(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train").mkdir()
            (root / "train" / "frame.jpg").touch()
            coco = {
                "info": {},
                "licenses": [],
                "categories": [],
                "annotations": [],
                "images": [{"id": 1, "file_name": "train/frame.jpg"}],
            }
            (root / "dataset.coco.json").write_text(json.dumps(coco))
            for directory, reference in ((root, "frame.jpg"), (root / "train", "frame.jpg"), (root, "train/frame.jpg")):
                with self.subTest(directory=directory.name, reference=reference):
                    csv_file = directory / "_classes.csv"
                    csv_file.write_text(f"filename,cat\n{reference},1\n")
                    [image] = folderparser.parsefolder(folder)["images"]
                    self.assertEqual(json.loads(image["annotationfile"]["rawText"])["images"], coco["images"])
                    csv_file.unlink()

    def test_exact_coco_paths_take_priority_over_an_ambiguous_csv_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = [{"id": 1, "file_name": "train/frame.jpg"}, {"id": 2, "file_name": "valid/frame.jpg"}]
            for image in images:
                file = root / image["file_name"]
                file.parent.mkdir()
                file.touch()
            (root / "_classes.csv").write_text("filename,cat\nframe.jpg,1\n")
            manifest = root / "dataset.coco.json"
            coco = {"images": images, "annotations": [], "categories": []}
            manifest.write_text(json.dumps(coco))

            parsed = folderparser.parsefolder(folder)["images"]
            self.assertEqual(len(parsed), 2)
            for item in parsed:
                [record] = json.loads(item["annotationfile"]["rawText"])["images"]
                self.assertEqual(record["file_name"], item["file"].lstrip("/"))

            # An uncovered split must not inherit a label from the ambiguous row.
            manifest.write_text(json.dumps({**coco, "images": images[:1]}))
            with self.assertRaisesRegex(ValueError, "Ambiguous image"):
                folderparser.parsefolder(folder)

    def test_split_relative_coco_paths_take_priority_over_a_shared_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "_classes.csv").write_text("filename,cat\nframe.jpg,1\n")
            for image_id, split in enumerate(("train", "valid")):
                directory = root / split
                (directory / "images").mkdir(parents=True)
                (directory / "images" / "frame.jpg").touch()
                record = {"id": image_id, "file_name": r"images\frame.jpg"}
                coco = {"images": [record], "annotations": [], "categories": []}
                (directory / "dataset.coco.json").write_text(json.dumps(coco))

            images = folderparser.parsefolder(folder)["images"]
            ids = {item["split"]: json.loads(item["annotationfile"]["rawText"])["images"][0]["id"] for item in images}
            self.assertEqual(ids, {"train": 0, "valid": 1})

            (root / "valid" / "dataset.coco.json").unlink()
            with self.assertRaisesRegex(ValueError, "Ambiguous image"):
                folderparser.parsefolder(folder)

    def test_jsonl_keeps_rows_in_order_for_equivalent_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "frame.jpg").touch()
            rows = [{"image": "frame.jpg", "suffix": "first"}, {"image": "./frame.jpg", "suffix": "second"}]
            metadata = {"image": 123, "status": "verified"}
            (root / "annotations.jsonl").write_text("\n".join(json.dumps(row) for row in [*rows, metadata]))
            [image] = folderparser.parsefolder(folder)["images"]
            self.assertEqual([json.loads(line) for line in image["annotationfile"]["rawText"].splitlines()], rows)

    def test_mixed_manifests_preserve_filename_lookup_at_the_dataset_root(self):
        for coco_name, csv_ref, expected in (
            ("frame.jpg", "frame.jpg", "annotation.csv"),
            ("asset/frame.jpg", "./frame.jpg", "annotation.csv"),
            ("frame.jpg", "./frame.jpg", "annotation.coco.json"),
        ):
            with self.subTest(coco_name=coco_name, reference=csv_ref), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "frame.jpg").touch()
                (root / "annotations").mkdir()
                csv_path = root / "annotations" / "boxes.csv" if csv_ref == "frame.jpg" else root / "B.csv"
                csv_path.write_text(f"filename,width,height,class,xmin,ymin,xmax,ymax\n{csv_ref},20,20,cat,1,2,3,4\n")
                coco = {
                    "info": {},
                    "licenses": [],
                    "categories": [],
                    "annotations": [],
                    "images": [{"id": 1, "file_name": coco_name}],
                }
                (root / ("z.json" if csv_ref == "frame.jpg" else "A.json")).write_text(json.dumps(coco))
                [image] = folderparser.parsefolder(folder)["images"]
                self.assertEqual(image["annotationfile"]["name"], expected)

    def test_root_coco_alias_does_not_promote_a_distant_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.jpg").touch()
            (root / "_classes.csv").write_text("filename,cat\na.jpg,1\n")
            (root / "annotations").mkdir()
            (root / "annotations" / "_classes.csv").write_text("filename,dog\na.jpg,1\n")
            coco = {"images": [{"id": 1, "file_name": "a.jpg"}], "annotations": [], "categories": []}
            (root / "z.json").write_text(json.dumps(coco))
            [image] = folderparser.parsefolder(folder, is_classification=True)["images"]
            self.assertEqual(image["annotationfile"]["labels"], ["cat"])

    def test_partial_shared_csv_does_not_turn_split_names_into_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid"):
                (root / split).mkdir()
                (root / split / "a.jpg").touch()
            (root / "annotations").mkdir()
            (root / "annotations" / "_classes.csv").write_text("filename,cat\ntrain/a.jpg,1\n")
            images = {i["split"]: i for i in folderparser.parsefolder(folder, is_classification=True)["images"]}
            self.assertEqual(images["train"]["annotationfile"]["labels"], ["cat"])
            self.assertNotIn("annotationfile", images["valid"])

    def test_unrelated_class_manifest_does_not_hide_a_folder_class(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "training").mkdir()
            (root / "training" / "a.jpg").touch()
            (root / "dog").mkdir()
            (root / "dog" / "b.jpg").touch()
            (root / "dog" / "_classes.csv").write_text("filename,dog\nb.jpg,1\n")
            images = folderparser.parsefolder(folder, is_classification=True)["images"]
            by_name = {image["name"]: image["annotationfile"] for image in images}
            self.assertEqual(by_name["a.jpg"]["classification_label"], "training")
            self.assertEqual(by_name["b.jpg"]["labels"], ["dog"])

    def test_multilabel_manifest_preserves_a_folder_class_inside_a_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train" / "training").mkdir(parents=True)
            (root / "train" / "training" / "other.jpg").touch()
            (root / "valid").mkdir()
            (root / "valid" / "_classes.csv").write_text("filename,cat\nmissing.jpg,1\n")
            [image] = folderparser.parsefolder(folder, is_classification=True)["images"]
            self.assertEqual(image["annotationfile"]["classification_label"], "training")

    def test_parse_chess(self):
        chessfolder = f"{thisdir}/../datasets/chess"
        parsed = folderparser.parsefolder(chessfolder)
        _assertJsonMatchesFile(parsed, f"{thisdir}/../output/parse-chess.json")

    def test_parse_sharks_coco(self):
        sharksfolder = f"{thisdir}/../datasets/sharks-tiny-coco"
        parsed = folderparser.parsefolder(sharksfolder)
        testImagePath = "/train/sharks_mp4-20_jpg.rf.90ba2e8e9ca0613f71359efb7ed48b26.jpg"
        testImage = [i for i in parsed["images"] if i["file"] == testImagePath][0]
        assert len(json.loads(testImage["annotationfile"]["rawText"])["annotations"]) == 5

    def test_parse_sharks_createml(self):
        sharksfolder = f"{thisdir}/../datasets/sharks-tiny-createml"
        parsed = folderparser.parsefolder(sharksfolder)
        testImagePath = "/train/sharks_mp4-20_jpg.rf.5359121123e86e016401ea2731e47949.jpg"
        testImage = [i for i in parsed["images"] if i["file"] == testImagePath][0]
        imgParsedAnnotations = json.loads(testImage["annotationfile"]["rawText"])
        assert len(imgParsedAnnotations) == 1
        imgReference = imgParsedAnnotations[0]
        assert len(imgReference["annotations"]) == 5

    def test_parse_sharks_yolov9(self):
        def test(sharksfolder):
            parsed = folderparser.parsefolder(sharksfolder)
            testImagePath = "/train/images/sharks_mp4-20_jpg.rf.5359121123e86e016401ea2731e47949.jpg"
            testImage = [i for i in parsed["images"] if i["file"] == testImagePath][0]
            expectAnnotationFile = "/train/labels/sharks_mp4-20_jpg.rf.5359121123e86e016401ea2731e47949.txt"
            assert testImage["annotationfile"]["file"] == expectAnnotationFile
            assert testImage["annotationfile"]["labelmap"] == {0: "fish", 1: "primary", 2: "shark"}

        test(f"{thisdir}/../datasets/sharks-tiny-yolov9")
        test(f"{thisdir}/../datasets/sharks-tiny-yolov9/")  # this was a bug once, can you believe it?

    def test_parse_mosquitos_csv(self):
        folder = f"{thisdir}/../datasets/mosquitos"
        parsed = folderparser.parsefolder(folder)
        testImagePath = "/train_10308.jpeg"
        testImage = [i for i in parsed["images"] if i["file"] == testImagePath][0]
        assert testImage["annotationfile"]["name"] == "annotation.csv"
        expected = "img_fName,img_w,img_h,class_label,bbx_xtl,bbx_ytl,bbx_xbr,bbx_ybr\n"
        expected += "train_10308.jpeg,1058,943,japonicus/koreicus,28,187,908,815\n"
        assert testImage["annotationfile"]["rawText"] == expected

    def test_parse_csv_skips_metadata_csv(self):
        # A metadata table lists the same images as the annotation CSV, and sorts before it.
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "train"))
            for name in ("a.jpg", "b.jpg"):
                open(os.path.join(tmpdir, "train", name), "wb").close()
            annotations = "filename,width,height,class,xmin,ymin,xmax,ymax\na.jpg,640,480,cat,10,20,110,220\n"
            with open(os.path.join(tmpdir, "train", "_annotations.csv"), "w") as f:
                f.write(annotations)
            with open(os.path.join(tmpdir, "metadata.csv"), "w") as f:
                f.write("filename,split,count,status\na.jpg,train,1,ok\nb.jpg,train,0,ok\n")

            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                parsed = folderparser.parsefolder(tmpdir)

        images = {i["file"]: i for i in parsed["images"]}
        self.assertEqual(images["/train/a.jpg"]["annotationfile"], {"name": "annotation.csv", "rawText": annotations})
        self.assertIsNone(images["/train/b.jpg"].get("annotationfile"))
        self.assertIn("/metadata.csv", stdout.getvalue())

    def test_paligemma_format(self):
        folder = f"{thisdir}/../datasets/paligemma"
        parsed = folderparser.parsefolder(folder)
        testImagePath = "/dataset/de48275e1ff70fab78bee31e09fc896d_png.rf.01a97b1ad053aa1e6525ac0451cee8b7.jpg"
        testImage = [i for i in parsed["images"] if i["file"] == testImagePath][0]
        assert testImage["annotationfile"]["name"] == "annotation.jsonl"
        expected = (
            '{"image": "de48275e1ff70fab78bee31e09fc896d_png.rf.01a97b1ad053aa1e6525ac0451cee8b7.jpg",'
            ' "prefix": "Which sector had the highest ROI in 2013?", "suffix": "Retail"}\n'
            '{"image": "de48275e1ff70fab78bee31e09fc896d_png.rf.01a97b1ad053aa1e6525ac0451cee8b7.jpg",'
            ' "prefix": "Which sector had the highest ROI in 2014?", "suffix": "Electronics"}'
        )
        assert testImage["annotationfile"]["rawText"] == expected

    def test_parse_classification_folder_structure(self):
        classification_folder = f"{thisdir}/../datasets/corrosion-singlelabel-classification"
        parsed = folderparser.parsefolder(classification_folder, is_classification=False)
        for img in parsed["images"]:
            self.assertIsNone(img.get("annotationfile"))

        parsed_classification = folderparser.parsefolder(classification_folder, is_classification=True)
        corrosion_images = [i for i in parsed_classification["images"] if "Corrosion" in i["dirname"]]
        self.assertTrue(len(corrosion_images) > 0)
        for img in corrosion_images:
            self.assertIsNotNone(img.get("annotationfile"))
            self.assertEqual(img["annotationfile"]["type"], "classification_folder")
            self.assertEqual(img["annotationfile"]["classification_label"], "Corrosion")
        no_corrosion_images = [i for i in parsed_classification["images"] if "no-corrosion" in i["dirname"]]
        self.assertTrue(len(no_corrosion_images) > 0)
        for img in no_corrosion_images:
            self.assertIsNotNone(img.get("annotationfile"))
            self.assertEqual(img["annotationfile"]["type"], "classification_folder")
            self.assertEqual(img["annotationfile"]["classification_label"], "no-corrosion")

    def test_parse_multilabel_classification_csv(self):
        folder = f"{thisdir}/../datasets/skinproblem-multilabel-classification"
        parsed = folderparser.parsefolder(folder, is_classification=True)
        images = {img["name"]: img for img in parsed["images"]}
        img1 = images.get("101_jpg.rf.ffb91e580c891eb04b715545274b2469.jpg")
        self.assertIsNotNone(img1)
        self.assertEqual(img1["annotationfile"]["type"], "classification_multilabel")
        self.assertEqual(set(img1["annotationfile"]["labels"]), {"Blackheads"})

    def test_coco_with_subdir_file_name_should_match_annotations(self):
        # COCO file_name includes a subdirectory, but the actual image is at dataset root.
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create nested image path: /2/100002/img.jpeg
            image_name = "example_2_100002_02f2f7c6e15f09b401575ae6.jpeg"
            image_relpath = os.path.join("2", "100002", image_name)
            image_path = os.path.join(tmpdir, image_name)
            # Create an empty image file (content not used by parser)
            open(image_path, "wb").close()

            # Create COCO annotation JSON at dataset root, referencing the image with subdir in file_name
            coco = {
                "info": {},
                "licenses": [],
                "categories": [{"id": 1, "name": "thing"}],
                "images": [
                    {
                        "id": 10000000,
                        "file_name": image_relpath.replace(os.sep, "/"),
                        "width": 800,
                        "height": 533,
                    }
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 10000000,
                        "category_id": 1,
                        "bbox": [10, 10, 100, 50],
                        "area": 5000,
                        "segmentation": [],
                        "iscrowd": 0,
                    }
                ],
            }
            coco_path = os.path.join(tmpdir, "_annotations.coco.json")
            with open(coco_path, "w") as f:
                json.dump(coco, f)

            parsed = folderparser.parsefolder(tmpdir)
            # Image entries store file with a leading slash relative to root
            expected_file_key = f"/{image_name}"
            img_entries = [i for i in parsed["images"] if i["file"] == expected_file_key]
            self.assertTrue(len(img_entries) == 1)
            img_entry = img_entries[0]

            # Expect annotationfile to be populated, but this currently fails due to basename-only matching
            self.assertIsNotNone(img_entry.get("annotationfile"))

    def test_coco_root_annotation_matches_images_in_subdirs(self):
        """Test that COCO annotation at root can match images in subdirectories.

        This tests the fix for the bug where annotation file dirname (/) didn't match
        image dirname (/1/100001), causing annotations to not be found.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create image in subdirectory
            subdir = os.path.join(tmpdir, "1", "100001")
            os.makedirs(subdir, exist_ok=True)
            image_name = "image.jpeg"
            image_path = os.path.join(subdir, image_name)
            open(image_path, "wb").close()

            # Create COCO annotation at root referencing image with subdirectory path
            coco = {
                "info": {},
                "licenses": [],
                "categories": [{"id": 1, "name": "object"}],
                "images": [
                    {
                        "id": 10000000,
                        "file_name": "1/100001/image.jpeg",
                        "width": 800,
                        "height": 600,
                    }
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 10000000,
                        "category_id": 1,
                        "bbox": [10, 20, 100, 200],
                        "area": 20000,
                        "segmentation": [[10, 20, 110, 20, 110, 220, 10, 220]],
                        "iscrowd": 0,
                    }
                ],
            }
            coco_path = os.path.join(tmpdir, "_annotations.coco.json")
            with open(coco_path, "w") as f:
                json.dump(coco, f)

            parsed = folderparser.parsefolder(tmpdir)

            # Find the image
            img_entries = [i for i in parsed["images"] if image_name in i["file"]]
            self.assertEqual(len(img_entries), 1, "Should find exactly one image")
            img_entry = img_entries[0]

            # Verify annotation was matched
            self.assertIsNotNone(img_entry.get("annotationfile"), "Image should have annotation")

            # Verify annotation content
            ann_data = json.loads(img_entry["annotationfile"]["rawText"])
            self.assertEqual(len(ann_data["images"]), 1, "Should have one image reference")
            self.assertEqual(len(ann_data["annotations"]), 1, "Should have one annotation")
            self.assertEqual(ann_data["annotations"][0]["bbox"], [10, 20, 100, 200])


class TestCocoImageMatching(unittest.TestCase):
    def _parse(self, image_paths, documents):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in image_paths:
                image = root / path
                image.parent.mkdir(parents=True, exist_ok=True)
                image.touch()
            for path, references in documents.items():
                annotation = root / path
                annotation.parent.mkdir(parents=True, exist_ok=True)
                data = {
                    "info": {},
                    "licenses": [],
                    "categories": [{"id": category, "name": str(category)} for _, category in references],
                    "images": [
                        {"id": i, "file_name": name, "width": 4, "height": 3} for i, (name, _) in enumerate(references)
                    ],
                    "annotations": [
                        {
                            "id": i,
                            "image_id": i,
                            "category_id": category,
                            "segmentation": {"size": [3, 4], "counts": [0, 3, 3, 3, 3]},
                        }
                        for i, (_, category) in enumerate(references)
                    ],
                }
                annotation.write_text(json.dumps(data), encoding="utf-8")
            parsed = folderparser.parsefolder(directory)
            return {image["file"]: json.loads(image["annotationfile"]["rawText"]) for image in parsed["images"]}

    def test_split_annotations_match_their_own_images(self):
        result = self._parse(
            ["train/same.jpg", "valid/same.jpg"],
            {
                "train/_annotations.coco.json": [("same.jpg", 11)],
                "valid/_annotations.coco.json": [("same.jpg", 22)],
            },
        )
        self.assertEqual(result["/train/same.jpg"]["annotations"][0]["category_id"], 11)
        self.assertEqual(result["/valid/same.jpg"]["annotations"][0]["category_id"], 22)
        self.assertEqual(
            result["/valid/same.jpg"]["annotations"][0]["segmentation"],
            {"size": [3, 4], "counts": [0, 3, 3, 3, 3]},
        )

    def test_one_coco_file_can_reference_duplicate_basenames(self):
        result = self._parse(
            ["train/same.jpg", "valid/same.jpg"],
            {"_annotations.coco.json": [("train/same.jpg", 11), ("valid/same.jpg", 22)]},
        )
        self.assertEqual(result["/train/same.jpg"]["annotations"][0]["category_id"], 11)
        self.assertEqual(result["/valid/same.jpg"]["annotations"][0]["category_id"], 22)

    def test_nested_coco_paths_are_normalized(self):
        for name in ("images/same.jpg", "images\\same.jpg", "./images/same.jpg", "train/images/same.jpg"):
            with self.subTest(name=name):
                result = self._parse(["train/images/same.jpg"], {"train/_annotations.coco.json": [(name, 11)]})
                self.assertEqual(result["/train/images/same.jpg"]["images"][0]["file_name"], name)

    def test_unique_basename_and_stem_fallbacks_still_work(self):
        for name in ("old/path/same.jpg", "C:\\old\\path\\same.jpg", "old/path/same.png"):
            with self.subTest(name=name):
                result = self._parse(["same.jpg"], {"_annotations.coco.json": [(name, 11)]})
                self.assertEqual(result["/same.jpg"]["annotations"][0]["category_id"], 11)

    def test_ambiguous_image_fallback_raises(self):
        with self.assertRaisesRegex(ValueError, "[Aa]mbiguous.*same"):
            self._parse(
                ["train/same.jpg", "valid/same.jpg"],
                {"_annotations.coco.json": [("old/same.jpg", 11)]},
            )

    def test_competing_coco_references_raise(self):
        cases = [
            {"first.coco.json": [("same.jpg", 11)], "second.coco.json": [("same.jpg", 22)]},
            {"_annotations.coco.json": [("old/same.jpg", 11), ("other/same.jpg", 22)]},
        ]
        for documents in cases:
            with self.subTest(documents=documents), self.assertRaisesRegex(ValueError, "[Aa]mbiguous.*same"):
                self._parse(["same.jpg"], documents)


def _assertJsonMatchesFile(actual, filename):
    with open(filename) as file:
        expected = json.load(file)
        return actual == expected

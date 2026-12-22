import json
import os
import re
from collections import Counter, defaultdict

from tqdm import tqdm

from . import image_utils

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".avif", ".heic"}
ANNOTATION_EXTENSIONS = {".txt", ".json", ".xml", ".csv", ".jsonl"}
LABELMAPS_EXTENSIONS = {".labels", ".yaml", ".yml"}
SPLIT_NAMES = ("valid", "train", "test")
# A directory that is a split as a whole: test/, validation/, train_set/. Not my_test/ or test_dataset/.
SPLIT_DIR = re.compile(
    r"(?:(?P<valid>valid(?:ation)?)|(?P<train>train(?:ing)?)|(?P<test>test(?:ing)?))(?:[-_ ]?(?:set|data|images))?",
    re.IGNORECASE,
)
# A split name at the start of a word, where a change of case also starts one: my_test, myTest, VOCtest, not latest.
SPLIT_WORDS = {
    name: re.compile(rf"(?:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[a-z]))(?i:{name})") for name in SPLIT_NAMES
}


def _patch_sep(filename):
    """
    Replace Windows style slashes to keep filenames consistent.

    Roboflow depend on it server side.
    """
    return filename.replace("\\", "/")


def parsefolder(folder, is_classification=False):
    folder = _patch_sep(folder).strip().rstrip("/")
    if not os.path.exists(folder):
        raise Exception(f"folder does not exist. {folder}")
    files = _list_files(folder)
    images = [f for f in files if f["extension"] in IMAGE_EXTENSIONS]
    _add_indices(images)
    _decide_split(images)
    annotations = [f for f in files if f["extension"] in ANNOTATION_EXTENSIONS]
    labelmaps = [f for f in files if f["extension"] in LABELMAPS_EXTENSIONS]
    labelmaps = _load_labelmaps(folder, labelmaps)
    _map_labelmaps_to_annotations(annotations, labelmaps)
    if not _map_annotations_to_images_1to1(images, annotations):
        annotations = _loadAnnotations(folder, annotations)
        _map_annotations_to_images_1tomany(images, annotations)
    if is_classification:
        _infer_classification_labels_from_folders(images)
    return {
        "location": folder,
        "images": images,
    }


def _alphanumkey(s):
    s = os.path.splitext(s)[0]
    # Split the string into two parts: all characters before the last digit sequence, and the last digit sequence
    match = re.match(r"(.*?)(\d*)$", s)
    if match:
        alpha_part = match.group(1)
        num_part = match.group(2)
        num_part = int(num_part) if num_part else 0
        return (alpha_part, num_part)
    else:
        return (s, 0)


def _list_files(folder):
    filedescriptors = []
    for root, dirs, files in os.walk(folder):
        for file in files:
            file_path = os.path.join(root, file)
            rel = os.path.relpath(file_path, folder)
            filedescriptors.append(_describe_file(f"/{rel}"))
    filedescriptors = sorted(filedescriptors, key=lambda x: _alphanumkey(x["file"]))
    return filedescriptors


def _add_indices(files):
    for i, f in enumerate(files):
        f["index"] = i


def _describe_file(f):
    f = _patch_sep(f)
    name = f.split("/")[-1]
    dirname = os.path.dirname(f)
    fullkey, extension = os.path.splitext(f)
    # Use case-insensitive replacement to support various directory naming conventions
    # (e.g., "Images", "images", "IMAGES", "Labels", "labels", "LABELS")
    fullkey2 = re.sub(r"/labels", "", fullkey, flags=re.IGNORECASE)
    fullkey2 = re.sub(r"/images", "", fullkey2, flags=re.IGNORECASE)
    key = os.path.splitext(name)[0]
    return {
        "file": f,
        "dirname": dirname,
        "name": name,
        "extension": extension.lower(),
        "key": key.lower(),
        "fullkey": fullkey.lower(),
        "fullkey2": fullkey2.lower(),
    }


def _map_annotations_to_images_1to1(images, annotations):
    imgmap = {i["fullkey"]: i for i in images}
    countmapped = 0
    for ann in annotations:
        image = imgmap.get(ann["fullkey"])
        if image:
            image["annotationfile"] = ann
            countmapped += 1
    if countmapped > 0:
        # Mixed YOLO layouts can have both adjacent and mirrored labels. Only
        # pair explicit labels/images directories; never reuse an exact match.
        image_counts = Counter(i["fullkey"] for i in images)
        mirrors = defaultdict(list)
        for ann in annotations:
            key = ann["fullkey"]
            if ann["extension"] != ".txt" or key in imgmap:
                continue
            candidates = [
                key[: match.start()] + "/images" + key[match.end() :] for match in re.finditer(r"/labels(?=/)", key)
            ]
            matches = [candidate for candidate in candidates if candidate in imgmap]
            if len(matches) == 1:
                mirrors[matches[0]].append(ann)
        for key, labels in mirrors.items():
            if image_counts[key] == 1 and len(labels) == 1:
                imgmap[key].setdefault("annotationfile", labels[0])
        return True
    imgmap = {i["fullkey2"]: i for i in images}
    for ann in annotations:
        image = imgmap.get(ann["fullkey2"])
        if image:
            image["annotationfile"] = ann
            countmapped += 1
    return countmapped > 0


def _map_annotations_to_images_1tomany(images, annotationFiles):
    image_path_to_annotation_files = _build_image_to_annotationfile_index(annotationFiles)
    imgRefMap, annotationMap = _build_image_and_annotation_maps(annotationFiles)

    for image in tqdm(images):
        # Get candidate annotation files for this image
        rel_path = image["file"].lstrip("/")
        candidate_annotations = (
            image_path_to_annotation_files.get(rel_path, [])
            or image_path_to_annotation_files.get(image["name"], [])
            or image_path_to_annotation_files.get(image["key"], [])
            or annotationFiles  # Fallback to all files for non-COCO formats
        )

        for annotationFile in candidate_annotations:
            format = annotationFile["parsedType"]
            filtered_annotations = _filterIndividualAnnotations(image, annotationFile, format, imgRefMap, annotationMap)
            if filtered_annotations:
                image["annotationfile"] = filtered_annotations
                break


def _build_image_to_annotationfile_index(annotationFiles):
    """Create an index mapping possible image path keys to annotation files that reference them.

    Keys include full relative path, basename, and stem to improve robustness across
    different dataset layouts. Supports coco, createml, csv, multilabel_csv, jsonl.
    """
    index = defaultdict(list)
    for annotationFile in annotationFiles:
        parsedType = annotationFile.get("parsedType")
        parsed = annotationFile.get("parsed")
        if not parsedType or parsed is None:
            continue

        if parsedType == "coco":
            for imageRef in parsed.get("images", []):
                file_name = _patch_sep(imageRef.get("file_name", "")).lstrip("/")
                if not file_name:
                    continue
                basename = os.path.basename(file_name)
                stem = os.path.splitext(basename)[0]
                index[file_name].append(annotationFile)
                index[basename].append(annotationFile)
                index[stem].append(annotationFile)

        elif parsedType == "createml":
            for entry in parsed:
                image_name = entry.get("image")
                if not image_name:
                    continue
                index[image_name].append(annotationFile)

        elif parsedType == "csv":
            for ld in parsed.get("lines", []):
                image_name = ld.get("file_name")
                if not image_name:
                    continue
                index[image_name].append(annotationFile)

        elif parsedType == "multilabel_csv":
            for row in parsed.get("rows", []):
                image_name = row.get("file_name")
                if not image_name:
                    continue
                index[image_name].append(annotationFile)

        elif parsedType == "jsonl":
            for entry in parsed:
                image_name = entry.get("image")
                if not image_name:
                    continue
                index[image_name].append(annotationFile)

    return index


def _build_image_and_annotation_maps(annotationFiles):
    imgRefMap = {}
    annotationMap = defaultdict(list)
    for annFile in annotationFiles:
        filename, parsed, parsedType = (
            annFile["file"],
            annFile["parsed"],
            annFile["parsedType"],
        )
        if parsedType == "coco":
            for imageRef in parsed["images"]:
                # Normalize and index by multiple forms to improve matching robustness
                file_name = _patch_sep(imageRef["file_name"]).lstrip("/")
                basename = os.path.basename(file_name)
                stem = os.path.splitext(basename)[0]

                # Prefer full relative path, but also allow basename and stem
                imgRefMap.update(
                    {
                        f"{filename}/{file_name}": imageRef,
                        f"{filename}/{basename}": imageRef,
                        f"{filename}/{stem}": imageRef,
                    }
                )
            for annotation in parsed["annotations"]:
                annotationMap[f"{filename}/{annotation['image_id']}"].append(annotation)
    return imgRefMap, annotationMap


def _filterIndividualAnnotations(image, annotation, format, imgRefMap, annotationMap):
    parsed = annotation["parsed"]
    if format == "coco":
        rel_path = image["file"].lstrip("/")
        imgReference = (
            # Try matching by full relative path first
            imgRefMap.get(f"{annotation['file']}/{rel_path}")
            # Fallback: basename with extension
            or imgRefMap.get(f"{annotation['file']}/{image['name']}")
            # Fallback: stem (no extension)
            or imgRefMap.get(f"{annotation['file']}/{image['key']}")
        )
        if imgReference:
            # workaround to make Annotations.js correctly identify this as coco in the backend
            fake_annotation = {
                "id": 999999999,
                "image_id": 999999999,
                "category_id": 0,
                "area": 1,
                "segmentation": [],
                "iscrowd": 0,
            }
            _annotation = {"name": "annotation.coco.json"}
            annotations_for_image = annotationMap.get(f"{annotation['file']}/{imgReference['id']}", [])
            _annotation["rawText"] = json.dumps(
                {
                    "info": parsed.get("info", {}),
                    "licenses": parsed.get("licenses", []),
                    "categories": parsed["categories"],
                    "images": [imgReference],
                    "annotations": annotations_for_image or [fake_annotation],
                }
            )
            return _annotation
    elif format == "createml":
        imgReferences = [i for i in parsed if i["image"] == image["name"]]
        if len(imgReferences) > 1:
            print(f"warning: found multiple image entries for image {image['file']} in {annotation['file']}")
        if imgReferences:
            imgReference = imgReferences[0]
            _annotation = {
                "name": "annotation.createml.json",
                "rawText": json.dumps([imgReference]),
            }
            return _annotation
    elif format == "csv":
        imgLines = [ld["line"] for ld in parsed["lines"] if ld["file_name"] == image["name"]]
        if imgLines:
            headers = parsed["headers"]
            _annotation = {
                "name": "annotation.csv",
                "rawText": "".join([headers] + imgLines),
            }
            return _annotation
        else:
            return None
    elif format == "multilabel_csv":
        rows = [r for r in parsed["rows"] if r["file_name"] == image["name"]]
        if rows:
            labels = rows[0]["labels"]
            return {"type": "classification_multilabel", "labels": labels}
        else:
            return None
    elif format == "jsonl":
        jsonlLines = [json.dumps(line) for line in parsed if line["image"] == image["name"]]
        if jsonlLines:
            _annotation = {"name": "annotation.jsonl", "rawText": "\n".join(jsonlLines)}
            return _annotation
    return None


def _loadAnnotations(folder, annotations):
    valid_extensions = {".json", ".csv", ".jsonl"}
    annotations = [a for a in annotations if a["extension"] in valid_extensions]
    annotations = [a for a in annotations if a["extension"] != ".csv" or _is_annotation_csv(folder, a)]
    for ann in annotations:
        extension = ann["extension"]
        if extension == ".json":
            with open(f"{folder}{ann['file']}") as f:
                parsed = json.load(f)
                parsedType = _guessAnnotationFileFormat(parsed, extension)
                if parsedType:
                    ann["parsed"] = parsed
                    ann["parsedType"] = parsedType
        elif extension == ".jsonl":
            ann["parsed"] = _read_jsonl(f"{folder}{ann['file']}")
            ann["parsedType"] = "jsonl"
        elif extension == ".csv":
            parsed = _parseAnnotationCSV(f"{folder}{ann['file']}")
            ann["parsed"] = parsed
            ann["parsedType"] = parsed.get("type", "csv")
    return annotations


def _is_annotation_csv(folder, ann):
    # _classes.csv holds multi-label classification. The rows of any other CSV go to the server, whose CSV
    # parser reads boxes only from rows of six or more columns: a narrower CSV, like a table of image metadata,
    # holds no annotations.
    if ann["name"] == "_classes.csv":
        return True
    with open(f"{folder}{ann['file']}") as f:
        columns = len(f.readline().split(","))
    if columns < 6:
        print(f"warning: skipping {ann['file']}: annotation CSVs have at least six columns")
    return columns >= 6


def _read_jsonl(path):
    data = []
    with open(path) as file:
        for linenum, line in enumerate(file, 1):
            if not line:
                continue
            try:
                json_object = json.loads(line.strip())
                data.append(json_object)
            except json.JSONDecodeError:
                print(f"Warning: Skipping invalid JSON line in {path}:{linenum}")
    return data


def _parseAnnotationCSV(filename):
    # TODO: use a proper CSV library?
    with open(filename) as f:
        lines = f.readlines()
    headers = [h.strip() for h in lines[0].split(",")]
    # Multi-label classification csv typically named _classes.csv
    if os.path.basename(filename) == "_classes.csv":
        parsed_lines = []
        for line in lines[1:]:
            parts = [p.strip() for p in line.split(",")]
            file_name = parts[0]
            labels = [headers[i] for i, v in enumerate(parts[1:], start=1) if v == "1"]
            parsed_lines.append({"file_name": file_name, "labels": labels})
        return {"type": "multilabel_csv", "rows": parsed_lines, "headers": headers}
    header_line = lines[0]
    lines = [{"file_name": ld.split(",")[0].strip(), "line": ld} for ld in lines[1:]]
    return {
        "headers": header_line,
        "lines": lines,
    }


def _guessAnnotationFileFormat(parsed, extension):
    if extension == ".json":
        if isinstance(parsed, dict):
            if isinstance(parsed.get("annotations"), list) and isinstance(parsed.get("images"), list):
                return "coco"
        elif isinstance(parsed, list):
            return "createml"
    return None


def _map_labelmaps_to_annotations(annotations, labelmaps):
    if not labelmaps:
        return
    labelmapmap = {lm["dirname"]: lm for lm in labelmaps}
    rootLabelmap = labelmapmap.get("/")
    if len(labelmapmap) < len(labelmaps):
        print("warning: unexpectedly found multiple labelmaps per directory")
        print([lm["file"] for lm in labelmaps])
    for ann in annotations:
        labelmap = labelmapmap.get(ann["dirname"]) or rootLabelmap
        if labelmap:
            if "error" in labelmap:
                raise labelmap["error"]
            ann["labelmap"] = labelmap["labelmap"]


def _load_labelmaps(folder, labelmaps):
    for labelmap in labelmaps:
        try:
            labelmap["labelmap"] = image_utils.load_labelmap(f"{folder}{labelmap['file']}")
        except image_utils.AmbiguousLabelMapError as error:
            # Ignore unrelated YAML files, but fail if this map is selected.
            labelmap["error"] = error
        except Exception:
            pass
    return [lm for lm in labelmaps if lm.get("labelmap") or "error" in lm]


def _decide_split(images):
    for i in images:
        i["split"] = _split_for_path(i["dirname"], i["file"])


def _split_for_path(dirname, file):
    # A split directory wins, topmost first, so class folders and filenames can't override it.
    for segment in dirname.split("/"):
        match = SPLIT_DIR.fullmatch(segment)
        if match:
            return match.lastgroup
    # Otherwise keep the old valid, train, test order, for names like valid_001.jpg and my_test_set/.
    stem = os.path.splitext(file)[0]
    return next((name for name in SPLIT_NAMES if SPLIT_WORDS[name].search(stem)), "train")


def _infer_classification_labels_from_folders(images):
    for image in images:
        if image.get("annotationfile"):
            continue
        dirname = image.get("dirname", "").strip("/")
        if not dirname or dirname == ".":
            # Skip images in root directory or invalid paths
            continue
        class_name = os.path.basename(dirname)
        if class_name and class_name != ".":
            image["annotationfile"] = {"classification_label": class_name, "type": "classification_folder"}

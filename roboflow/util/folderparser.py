import json
import os
import posixpath
import re
from collections import Counter, defaultdict

from tqdm import tqdm

from . import image_utils

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".avif", ".heic"}
ANNOTATION_EXTENSIONS = {".txt", ".json", ".xml", ".csv", ".jsonl"}
LABELMAPS_EXTENSIONS = {".labels", ".yaml", ".yml"}


SPLIT_DIRECTORIES = {
    "train": "train",
    "training": "train",
    "val": "valid",
    "valid": "valid",
    "validation": "valid",
    "test": "test",
    "testing": "test",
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
    elif not is_classification:
        _map_remaining_coco(folder, images, annotations)
    if is_classification:
        # A shared CSV can target a split without living in it. An unrelated
        # class folder with its own CSV does not establish a split layout.
        has_split_manifest = any(
            a.get("parsedType") == "multilabel_csv" and _directory_split(a["dirname"]) is not None for a in annotations
        ) or any(
            image.get("annotationfile", {}).get("type") == "classification_multilabel"
            and _directory_split(image["dirname"]) is not None
            for image in images
        )
        _infer_classification_labels_from_folders(images, has_split_manifest)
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


def _directory_split(directory):
    """Return the outermost split, ignoring class folders nested inside it."""
    for part in directory.lower().split("/"):
        if part in SPLIT_DIRECTORIES:
            return SPLIT_DIRECTORIES[part]
    return None


def _resolve_image_reference(reference, manifest, paths, paths_by_name, coco):
    """Prefer explicit paths, adjacent files, files in the same subtree, then a unique basename."""
    name = _patch_sep(reference)
    directory = manifest["dirname"]
    local_path = posixpath.normpath(posixpath.join(directory, name))
    if local_path in paths:
        return local_path, 0 if "/" in name or directory == "/" else 1
    if "/" in name:
        if not name.startswith(("./", "../")):
            root_path = posixpath.normpath("/" + name.lstrip("/"))
            if root_path in paths:
                return root_path, 0
        return None, 0

    matches = paths_by_name.get(name, [])
    while directory != "/" and matches:
        nearby = [p for p in matches if p.startswith(directory + "/")]
        if nearby:
            matches = nearby
            break
        if posixpath.basename(directory).lower() in SPLIT_DIRECTORIES:
            # Parallel trees (annotations/train and images/train) need not share
            # a parent. Never borrow an image from a different explicit split.
            split = _directory_split(directory)
            same_split = [p for p in matches if _directory_split(posixpath.dirname(p)) == split]
            if same_split:
                matches = same_split
                break
            if len(matches) == 1 and _directory_split(posixpath.dirname(matches[0])) is None:
                return matches[0], 3
            return None, 0
        directory = posixpath.dirname(directory)
    if len(matches) > 1:
        # Only exact COCO paths outrank this fallback unconditionally; basename
        # and stem aliases must not hide an ambiguous row in another split.
        if all("/" in p.lstrip("/") and p.lstrip("/") in coco for p in matches):
            return None, 0
        raise ValueError(
            f"Ambiguous image {reference!r} in {manifest['file']}: {', '.join(matches)}. Use a relative path."
        )
    if not matches:
        return None, 0
    return matches[0], 3 if directory == "/" else 2


def _map_annotations_to_images_1tomany(images, annotationFiles):
    index = _build_image_to_annotationfile_index(annotationFiles)
    imgRefMap, annotationMap = _build_image_and_annotation_maps(annotationFiles)
    paths = {im["file"] for im in images}
    paths_by_name = defaultdict(list)
    for image in images:
        paths_by_name[image["name"]].append(image["file"])

    # Resolve each distinct manifest/reference pair once. Different spellings of the
    # same path in one manifest can carry different boxes or prompts for that image.
    named = defaultdict(dict)
    coco = {}
    for reference, files in index.items():
        for manifest in files:
            if manifest["parsedType"] == "coco":
                coco[reference] = manifest
                break

    for reference, files in index.items():
        for filename, manifest in {f["file"]: f for f in files}.items():
            if manifest["parsedType"] == "coco":
                continue
            target, rank = _resolve_image_reference(reference, manifest, paths, paths_by_name, coco)
            if target is not None:
                previous, references = named[target].get(filename, (rank, set()))
                references.add(reference)
                named[target][filename] = (min(rank, previous), references)

    by_path = {f["file"]: f for f in annotationFiles}
    order = {filename: i for i, filename in enumerate(by_path)}
    for image in tqdm(images):
        candidates = named.get(image["file"], {}).copy()
        # COCO keeps the first matching manifest from its path/name/stem index.
        rel_path = image["file"].lstrip("/")
        for rank, key in ((-1, rel_path), (3, image["name"]), (4, image["key"])):
            if key not in coco:
                continue
            filename = coco[key]["file"]
            if rel_path == image["name"] and key == rel_path:
                # A root image used the same lookup key for exact and bare references.
                # Preserve file order for those bare rows, including a flattened COCO alias.
                original = imgRefMap[f"{filename}/{key}"]["file_name"]
                rank = 0 if _patch_sep(original).lstrip("/") == key else 3
                # A COCO alias must not turn a distant fallback into a tie with a local manifest.
                best_bare = min((priority for priority, refs in candidates.values() if key in refs), default=None)
                candidates = {
                    p: (rank if key in refs else max(1, priority), refs)
                    for p, (priority, refs) in candidates.items()
                    if key not in refs or priority == best_bare
                }
            candidates[filename] = (rank, set())
            break
        if not candidates:
            continue
        best_rank = min(rank for rank, _ in candidates.values())
        best = [p for p, (rank, _) in candidates.items() if rank == best_rank]
        named_matches = [p for p in best if by_path[p]["parsedType"] != "coco"]
        if len(named_matches) > 1:
            raise ValueError(f"Ambiguous annotations for {image['file']}: {', '.join(named_matches)}")
        for filename in sorted(best, key=order.__getitem__):
            manifest = by_path[filename]
            filtered = _filterIndividualAnnotations(
                image, manifest, manifest["parsedType"], imgRefMap, annotationMap, candidates[filename][1]
            )
            if filtered:
                image["annotationfile"] = filtered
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
                if not isinstance(image_name, str) or not image_name:
                    continue
                index[image_name].append(annotationFile)

        elif parsedType == "csv":
            for ld in parsed.get("lines", []):
                image_name = ld.get("file_name")
                if not isinstance(image_name, str) or not image_name:
                    continue
                index[image_name].append(annotationFile)

        elif parsedType == "multilabel_csv":
            for row in parsed.get("rows", []):
                image_name = row.get("file_name")
                if not isinstance(image_name, str) or not image_name:
                    continue
                index[image_name].append(annotationFile)

        elif parsedType == "jsonl":
            for entry in parsed:
                image_name = entry.get("image")
                if not isinstance(image_name, str) or not image_name:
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


def _map_remaining_coco(folder, images, annotations):
    """Match shared COCO rows alongside sidecars without reusing a label across splits."""
    manifests = {}
    for ann in annotations:
        if ann["extension"] != ".json":
            continue
        # Don't add parsed data to a JSON sidecar sent directly to the server.
        manifest = ann.copy()
        try:
            _loadAnnotations(folder, [manifest])
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Unrelated JSON files weren't required for sidecar uploads.
            continue
        if manifest.get("parsedType") == "coco" and isinstance(manifest["parsed"].get("categories"), list):
            manifests[ann["file"]] = manifest
    if not manifests:
        return

    # A manifest can itself share a stem with an image and hide its real sidecar.
    for image in images:
        image.pop("annotationfile", None)
    sidecars = [a for a in annotations if a["file"] not in manifests]
    _map_annotations_to_images_1to1(images, sidecars)
    stems = Counter(image["fullkey"] for image in images)
    for image in images:
        if "annotationfile" in image and stems[image["fullkey"]] > 1:
            sidecar = image["annotationfile"]["file"]
            raise ValueError(f"Ambiguous sidecar {sidecar}: multiple images have the same stem")

    # Index both COCO spellings, keeping the directory when a reference omits
    # the extension. A stem can name several files and must not pick one by order.
    aliases = defaultdict(list)
    paths_by_name = defaultdict(list)
    for image in images:
        for key in {image["name"], posixpath.splitext(image["name"])[0], image["key"]}:
            alias = posixpath.join(image["dirname"], key)
            if alias not in aliases:
                paths_by_name[key].append(alias)
            aliases[alias].append(image)

    for manifest in manifests.values():
        parsed = manifest["parsed"]
        rows = defaultdict(list)
        for annotation in parsed["annotations"]:
            rows[annotation["image_id"]].append(annotation)
        seen_ids = set()
        for ref in parsed["images"]:
            if ref["id"] in seen_ids:
                raise ValueError(f"Duplicate image ID {ref['id']} in {manifest['file']}")
            seen_ids.add(ref["id"])
            name = _patch_sep(ref["file_name"])
            target, _ = _resolve_image_reference(name, manifest, aliases, paths_by_name, {})
            # A flattened export can keep the original subdirectory in file_name.
            basename = posixpath.basename(name)
            if target is None and "/" in name and len(paths_by_name.get(basename, [])) == 1:
                candidate = paths_by_name[basename][0]
                split = _directory_split(posixpath.dirname(name)) or _directory_split(manifest["dirname"])
                if split is None or _directory_split(posixpath.dirname(candidate)) in (None, split):
                    target = candidate
            if target is None:
                continue
            if len(aliases[target]) != 1:
                raise ValueError(f"Ambiguous image {name!r} in {manifest['file']}")
            image = aliases[target][0]
            if "annotationfile" in image:
                raise ValueError(f"Ambiguous annotations for {image['file']}: also referenced by {manifest['file']}")
            image["annotationfile"] = _coco_annotation(parsed, ref, rows[ref["id"]])


def _coco_annotation(parsed, image_ref, annotations_for_image):
    """Serialize one COCO image using the upload API's empty-image convention."""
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
    _annotation["rawText"] = json.dumps(
        {
            "info": parsed.get("info", {}),
            "licenses": parsed.get("licenses", []),
            "categories": parsed["categories"],
            "images": [image_ref],
            "annotations": annotations_for_image or [fake_annotation],
        }
    )
    return _annotation


def _filterIndividualAnnotations(image, annotation, format, imgRefMap, annotationMap, references):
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
            rows = annotationMap.get(f"{annotation['file']}/{imgReference['id']}", [])
            return _coco_annotation(parsed, imgReference, rows)
    elif format == "createml":
        imgReferences = [i for i in parsed if isinstance(i.get("image"), str) and i["image"] in references]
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
        imgLines = [ld["line"] for ld in parsed["lines"] if ld["file_name"] in references]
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
        rows = [r for r in parsed["rows"] if r["file_name"] in references]
        if rows:
            labels = rows[0]["labels"]
            return {"type": "classification_multilabel", "labels": labels}
        else:
            return None
    elif format == "jsonl":
        jsonlLines = [
            json.dumps(line) for line in parsed if isinstance(line.get("image"), str) and line["image"] in references
        ]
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
        fullkey = i["fullkey"]
        if "valid" in fullkey:
            i["split"] = "valid"
        elif "train" in fullkey:
            i["split"] = "train"
        elif "test" in fullkey:
            i["split"] = "test"
        else:
            i["split"] = "train"


def _infer_classification_labels_from_folders(images, has_split_manifest=False):
    for image in images:
        if image.get("annotationfile"):
            continue
        dirname = image.get("dirname", "").strip("/")
        if not dirname or dirname == ".":
            # Skip images in root directory or invalid paths
            continue
        class_name = os.path.basename(dirname)
        if has_split_manifest:
            # A split (or its images directory) holds data. Deeper class folders can
            # legitimately be called "training" or "test".
            parts = dirname.lower().split("/")
            for index, part in enumerate(parts):
                if part in SPLIT_DIRECTORIES:
                    if parts[index + 1 :] in ([], ["images"]):
                        class_name = None
                    break
        if class_name and class_name != ".":
            image["annotationfile"] = {"classification_label": class_name, "type": "classification_folder"}

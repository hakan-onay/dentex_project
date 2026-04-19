import json
from pathlib import Path
from typing import Dict, List


def load_json(json_path: Path) -> dict:
    if not json_path.exists():
        raise FileNotFoundError(f"JSON bulunamadı: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_category_map(categories_list):
    if not categories_list:
        return {}

    return {
        cat["id"]: cat.get("name", f"class_{cat['id']}")
        for cat in categories_list
    }


def parse_coco_annotations(json_path: Path, image_dir: Path) -> List[Dict]:
    data = load_json(json_path)

    images = data.get("images", [])
    annotations = data.get("annotations", [])

    category_map = build_category_map(data.get("categories", []))
    category_map_1 = build_category_map(data.get("categories_1", []))
    category_map_2 = build_category_map(data.get("categories_2", []))
    category_map_3 = build_category_map(data.get("categories_3", []))

    image_map = {}
    for img in images:
        image_map[img["id"]] = {
            "image_id": img["id"],
            "file_name": img["file_name"],
            "image_path": str(image_dir / img["file_name"]),
            "width": img.get("width"),
            "height": img.get("height"),
            "annotations": [],
        }

    for ann in annotations:
        image_id = ann["image_id"]
        if image_id not in image_map:
            continue

        category_id = ann.get("category_id")
        category_name = category_map.get(category_id) if category_id is not None else None

        category_id_1 = ann.get("category_id_1")
        category_id_2 = ann.get("category_id_2")
        category_id_3 = ann.get("category_id_3")

        category_name_1 = category_map_1.get(category_id_1) if category_id_1 is not None else None
        category_name_2 = category_map_2.get(category_id_2) if category_id_2 is not None else None
        category_name_3 = category_map_3.get(category_id_3) if category_id_3 is not None else None

        image_map[image_id]["annotations"].append({
            "annotation_id": ann.get("id"),
            "bbox_xywh": ann.get("bbox", []),
            "segmentation": ann.get("segmentation", []),
            "area": ann.get("area"),
            "iscrowd": ann.get("iscrowd", 0),

            "category_id": category_id,
            "category_name": category_name,

            "category_id_1": category_id_1,
            "category_name_1": category_name_1,

            "category_id_2": category_id_2,
            "category_name_2": category_name_2,

            "category_id_3": category_id_3,
            "category_name_3": category_name_3,
        })

    return list(image_map.values())
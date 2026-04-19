from typing import List, Dict

from src.data.dataset_parser import parse_coco_annotations
from src.config.paths import (
    TRAIN_QUADRANT_JSON,
    TRAIN_QUADRANT_XRAYS,
    TRAIN_QE_JSON,
    TRAIN_QE_XRAYS,
    TRAIN_QED_JSON,
    TRAIN_QED_XRAYS,
)


def flatten_records(records: List[Dict], source_task: str) -> List[Dict]:
    flat_samples = []

    for record in records:
        for ann in record["annotations"]:
            flat_samples.append({
                "image_id": record["image_id"],
                "file_name": record["file_name"],
                "image_path": record["image_path"],
                "width": record["width"],
                "height": record["height"],
                "bbox_xywh": ann["bbox_xywh"],
                "segmentation": ann["segmentation"],
                "area": ann["area"],
                "iscrowd": ann["iscrowd"],

                "quadrant": ann.get("category_name_1") or ann.get("category_name"),
                "tooth_enumeration": ann.get("category_name_2"),
                "disease": ann.get("category_name_3"),

                "source_task": source_task,
            })

    return flat_samples


def build_all_datasets() -> Dict[str, List[Dict]]:
    quadrant_records = parse_coco_annotations(TRAIN_QUADRANT_JSON, TRAIN_QUADRANT_XRAYS)
    qe_records = parse_coco_annotations(TRAIN_QE_JSON, TRAIN_QE_XRAYS)
    qed_records = parse_coco_annotations(TRAIN_QED_JSON, TRAIN_QED_XRAYS)

    quadrant_flat = flatten_records(quadrant_records, "quadrant")
    qe_flat = flatten_records(qe_records, "quadrant-enumeration")
    qed_flat = flatten_records(qed_records, "quadrant-enumeration-disease")

    return {
        "quadrant": quadrant_flat,
        "quadrant_enumeration": qe_flat,
        "quadrant_enumeration_disease": qed_flat,
    }


if __name__ == "__main__":
    datasets = build_all_datasets()

    for name, samples in datasets.items():
        print("=" * 60)
        print(name)
        print("=" * 60)
        print(f"Toplam annotation kaydı: {len(samples)}")

        if samples:
            print("İlk örnek:")
            print(samples[0])
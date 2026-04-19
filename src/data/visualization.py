from pathlib import Path
import cv2

from src.data.dataset_parser import parse_coco_annotations
from src.config.paths import (
    TRAIN_QUADRANT_JSON,
    TRAIN_QUADRANT_XRAYS,
    TRAIN_QE_JSON,
    TRAIN_QE_XRAYS,
    TRAIN_QED_JSON,
    TRAIN_QED_XRAYS,
    FIGURES_DIR,
)


def get_label_from_annotation(ann: dict, label_mode: str = "auto") -> str:
    if label_mode == "category_name":
        return str(ann.get("category_name"))
    elif label_mode == "category_name_1":
        return str(ann.get("category_name_1"))
    elif label_mode == "category_name_2":
        return str(ann.get("category_name_2"))
    elif label_mode == "category_name_3":
        return str(ann.get("category_name_3"))
    else:
        parts = []
        if ann.get("category_name_1") is not None:
            parts.append(f"Q{ann['category_name_1']}")
        if ann.get("category_name_2") is not None:
            parts.append(f"T{ann['category_name_2']}")
        if ann.get("category_name_3") is not None:
            parts.append(str(ann["category_name_3"]))
        if ann.get("category_name") is not None and not parts:
            parts.append(str(ann["category_name"]))
        return " | ".join(parts) if parts else "unknown"


def draw_annotations(record: dict, output_path: Path, label_mode: str = "auto") -> None:
    image_path = record["image_path"]
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {image_path}")

    for ann in record["annotations"]:
        bbox = ann["bbox_xywh"]
        label = get_label_from_annotation(ann, label_mode=label_mode)

        x, y, w, h = bbox
        x1, y1 = int(x), int(y)
        x2, y2 = int(x + w), int(y + h)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def visualize_dataset_sample(json_path, image_dir, sample_index: int, output_name: str, label_mode: str = "auto") -> None:
    records = parse_coco_annotations(json_path, image_dir)

    if sample_index >= len(records):
        raise IndexError(f"sample_index çok büyük. Maksimum: {len(records)-1}")

    record = records[sample_index]
    output_path = FIGURES_DIR / output_name
    draw_annotations(record, output_path, label_mode=label_mode)

    print(f"Görselleştirme kaydedildi: {output_path}")


if __name__ == "__main__":
    visualize_dataset_sample(
        TRAIN_QUADRANT_JSON,
        TRAIN_QUADRANT_XRAYS,
        sample_index=0,
        output_name="quadrant_sample_0.png",
        label_mode="category_name"
    )

    visualize_dataset_sample(
        TRAIN_QE_JSON,
        TRAIN_QE_XRAYS,
        sample_index=0,
        output_name="quadrant_enumeration_sample_0.png",
        label_mode="auto"
    )

    visualize_dataset_sample(
        TRAIN_QED_JSON,
        TRAIN_QED_XRAYS,
        sample_index=0,
        output_name="quadrant_enumeration_disease_sample_0.png",
        label_mode="auto"
    )
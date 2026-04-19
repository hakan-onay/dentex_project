from src.data.dataset_parser import parse_coco_annotations
from src.config.paths import (
    TRAIN_QUADRANT_JSON,
    TRAIN_QUADRANT_XRAYS,
    TRAIN_QE_JSON,
    TRAIN_QE_XRAYS,
    TRAIN_QED_JSON,
    TRAIN_QED_XRAYS,
)


def print_dataset_summary(name: str, json_path, image_dir):
    records = parse_coco_annotations(json_path, image_dir)

    print("=" * 60)
    print(name)
    print("=" * 60)
    print(f"Toplam görüntü: {len(records)}")

    annotated_images = sum(1 for r in records if r["annotations"])
    total_annotations = sum(len(r["annotations"]) for r in records)

    print(f"Annotation içeren görüntü: {annotated_images}")
    print(f"Toplam annotation: {total_annotations}")

    if records:
        first = records[0]
        print("\nÖrnek kayıt:")
        print(first)

        category_names = sorted({
            ann["category_name"]
            for record in records
            for ann in record["annotations"]
            if ann["category_name"] is not None
        })

        category_names_1 = sorted({
            str(ann["category_name_1"])
            for record in records
            for ann in record["annotations"]
            if ann["category_name_1"] is not None
        })

        category_names_2 = sorted({
            str(ann["category_name_2"])
            for record in records
            for ann in record["annotations"]
            if ann["category_name_2"] is not None
        })

        category_names_3 = sorted({
            str(ann["category_name_3"])
            for record in records
            for ann in record["annotations"]
            if ann["category_name_3"] is not None
        })

        print("\nCategory örnekleri (tek seviye):")
        print(category_names[:20])

        print("\nCategory örnekleri (seviye 1):")
        print(category_names_1[:20])

        print("\nCategory örnekleri (seviye 2):")
        print(category_names_2[:20])

        print("\nCategory örnekleri (seviye 3):")
        print(category_names_3[:20])


def main():
    print_dataset_summary(
        "DENTEX QUADRANT",
        TRAIN_QUADRANT_JSON,
        TRAIN_QUADRANT_XRAYS
    )

    print()
    print_dataset_summary(
        "DENTEX QUADRANT ENUMERATION",
        TRAIN_QE_JSON,
        TRAIN_QE_XRAYS
    )

    print()
    print_dataset_summary(
        "DENTEX QUADRANT ENUMERATION DISEASE",
        TRAIN_QED_JSON,
        TRAIN_QED_XRAYS
    )


if __name__ == "__main__":
    main()
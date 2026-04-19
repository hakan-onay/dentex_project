import json
import random
from pathlib import Path

from src.data.dataset_builder import build_all_datasets
from src.config.paths import SPLITS_DIR
from src.config.settings import LOW_LABEL_RATIOS, SEED


def group_samples_by_image(samples):
    grouped = {}
    for sample in samples:
        image_path = sample["image_path"]
        if image_path not in grouped:
            grouped[image_path] = []
        grouped[image_path].append(sample)
    return grouped


def build_qed_image_records(samples):
    grouped = group_samples_by_image(samples)

    image_records = []
    for image_path, anns in grouped.items():
        first = anns[0]
        diseases = sorted(set(
            ann["disease"] for ann in anns if ann["disease"] is not None
        ))

        image_records.append({
            "image_id": first["image_id"],
            "file_name": first["file_name"],
            "image_path": first["image_path"],
            "annotation_count": len(anns),
            "diseases": diseases,
        })

    return image_records


def create_low_label_splits(image_records, ratios, seed=42):
    rng = random.Random(seed)
    image_records = image_records.copy()
    rng.shuffle(image_records)

    total = len(image_records)
    split_dict = {}

    for ratio in ratios:
        sample_count = max(1, int(total * ratio))
        selected = image_records[:sample_count]

        split_name = f"{int(ratio * 100)}pct"
        split_dict[split_name] = {
            "ratio": ratio,
            "num_images": len(selected),
            "images": selected,
        }

    return split_dict


def save_splits(split_dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_data in split_dict.items():
        out_path = output_dir / f"{split_name}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(split_data, f, indent=2, ensure_ascii=False)

        print(f"Kaydedildi: {out_path}")


def main():
    datasets = build_all_datasets()
    qed_samples = datasets["quadrant_enumeration_disease"]

    image_records = build_qed_image_records(qed_samples)
    print(f"Toplam annotated QED görüntüsü: {len(image_records)}")

    split_dict = create_low_label_splits(
        image_records=image_records,
        ratios=LOW_LABEL_RATIOS,
        seed=SEED
    )

    save_splits(split_dict, SPLITS_DIR)

    print("\nÖzet:")
    for split_name, split_data in split_dict.items():
        print(f"{split_name}: {split_data['num_images']} görüntü")


if __name__ == "__main__":
    main()
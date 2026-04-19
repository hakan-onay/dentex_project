from pathlib import Path

from src.data.dataset_builder import build_all_datasets
from src.detection.detector_dataset import DentexDetectionDataset, filter_samples_by_split
from src.config.paths import SPLITS_DIR


def main():
    datasets = build_all_datasets()
    qed_samples = datasets["quadrant_enumeration_disease"]

    split_path = SPLITS_DIR / "10pct.json"
    filtered_samples = filter_samples_by_split(qed_samples, split_path)

    dataset = DentexDetectionDataset(
        samples=filtered_samples,
        label_type="disease"
    )

    print("=" * 60)
    print("DETECTOR DATASET TEST")
    print("=" * 60)
    print(f"Toplam image record sayısı: {len(dataset)}")
    print(f"Label map: {dataset.label_to_id}")

    image, target = dataset[0]

    print("\nİlk örnek:")
    print(f"Image shape: {image.shape}")
    print(f"Boxes shape: {target['boxes'].shape}")
    print(f"Labels: {target['labels']}")
    print(f"File: {target['file_name']}")


if __name__ == "__main__":
    main()
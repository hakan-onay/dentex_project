from collections import Counter
from src.data.dataset_builder import build_all_datasets


def print_counter(title: str, counter: Counter, top_k: int = None):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    items = counter.most_common(top_k)
    for key, value in items:
        print(f"{key}: {value}")


def analyze_samples(samples, dataset_name: str):
    print("\n" + "#" * 70)
    print(f"DATASET: {dataset_name}")
    print("#" * 70)

    print(f"Toplam annotation kaydı: {len(samples)}")
    unique_images = len(set(s["image_path"] for s in samples))
    print(f"Benzersiz görüntü sayısı: {unique_images}")

    quadrant_counter = Counter(
        str(s["quadrant"]) for s in samples if s["quadrant"] is not None
    )
    tooth_counter = Counter(
        str(s["tooth_enumeration"]) for s in samples if s["tooth_enumeration"] is not None
    )
    disease_counter = Counter(
        str(s["disease"]) for s in samples if s["disease"] is not None
    )

    if quadrant_counter:
        print_counter("Quadrant dağılımı", quadrant_counter)

    if tooth_counter:
        print_counter("Tooth enumeration dağılımı", tooth_counter)

    if disease_counter:
        print_counter("Disease dağılımı", disease_counter)

    images_with_no_label = unique_images - len(set(
        s["image_path"] for s in samples if s["disease"] is not None or s["quadrant"] is not None
    ))
    print(f"\nEtiket içeren görüntülere göre boşta kalan görüntü farkı: {images_with_no_label}")


def main():
    datasets = build_all_datasets()

    analyze_samples(datasets["quadrant"], "quadrant")
    analyze_samples(datasets["quadrant_enumeration"], "quadrant_enumeration")
    analyze_samples(datasets["quadrant_enumeration_disease"], "quadrant_enumeration_disease")


if __name__ == "__main__":
    main()
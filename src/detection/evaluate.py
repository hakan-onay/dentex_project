import argparse
from pathlib import Path

import cv2
import torch

from src.data.dataset_builder import build_all_datasets
from src.detection.detector_dataset import DentexDetectionDataset, filter_samples_by_split
from src.detection.model_factory import get_faster_rcnn_model
from src.config.paths import SPLITS_DIR, CHECKPOINTS_DETECTION_DIR, CHECKPOINTS_SSL_DIR, OUTPUTS_DIR


def draw_predictions(image_tensor, prediction, id_to_label, output_path: Path, score_threshold: float = 0.65):
    image = image_tensor.permute(1, 2, 0).cpu().numpy()
    image = (image * 255).astype("uint8").copy()
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    boxes = prediction["boxes"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()

    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = map(int, box)
        class_name = id_to_label.get(int(label), f"class_{label}")
        text = f"{class_name}: {score:.2f}"

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="10pct")
    parser.add_argument("--label-type", type=str, default="disease")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--use-ssl", action="store_true")
    parser.add_argument("--init-mode", type=str, default="random", choices=["random", "coco"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    datasets = build_all_datasets()
    qed_samples = datasets["quadrant_enumeration_disease"]

    split_path = SPLITS_DIR / f"{args.split}.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Split dosyası bulunamadı: {split_path}")

    filtered_samples = filter_samples_by_split(qed_samples, split_path)

    dataset = DentexDetectionDataset(
        samples=filtered_samples,
        label_type=args.label_type
    )

    num_classes = len(dataset.label_to_id) + 1

    ssl_checkpoint_path = None
    if args.use_ssl:
        ssl_checkpoint_path = CHECKPOINTS_SSL_DIR / "ssl_simsiam_resnet50.pth"
        if not ssl_checkpoint_path.exists():
            raise FileNotFoundError(f"SSL checkpoint bulunamadı: {ssl_checkpoint_path}")

    model = get_faster_rcnn_model(
        num_classes=num_classes,
        ssl_checkpoint_path=ssl_checkpoint_path if args.use_ssl else None,
        device=device,
        init_mode=args.init_mode
    )

    run_type = "ssl" if args.use_ssl else "baseline"
    ckpt_name = f"{run_type}_fasterrcnn_{args.label_type}_{args.split}.pth"
    ckpt_path = CHECKPOINTS_DETECTION_DIR / ckpt_name

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {ckpt_path}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()

    id_to_label = {v: k for k, v in dataset.label_to_id.items()}

    output_dir = OUTPUTS_DIR / "predictions" / f"{run_type}_{args.label_type}_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i in range(min(args.num_images, len(dataset))):
            image, target = dataset[i]
            prediction = model([image.to(device)])[0]

            output_path = output_dir / f"prediction_{i}_{target['file_name']}"
            draw_predictions(
                image_tensor=image,
                prediction=prediction,
                id_to_label=id_to_label,
                output_path=output_path,
                score_threshold=args.threshold
            )

            print(f"Tahmin görseli kaydedildi: {output_path}")


if __name__ == "__main__":
    main()
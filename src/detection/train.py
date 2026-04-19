import argparse
import json

import torch
from torch.utils.data import DataLoader

from src.data.dataset_builder import build_all_datasets
from src.detection.detector_dataset import DentexDetectionDataset, filter_samples_by_split
from src.detection.model_factory import get_faster_rcnn_model
from src.config.paths import (
    SPLITS_DIR,
    CHECKPOINTS_DETECTION_DIR,
    CHECKPOINTS_SSL_DIR,
    LOGS_DIR,
)


def collate_fn(batch):
    return tuple(zip(*batch))


def set_backbone_trainable(model, trainable: bool):
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def build_optimizer(model, head_lr: float, backbone_lr: float):
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})

    return torch.optim.AdamW(param_groups)


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    epoch_loss = 0.0

    for images, targets in dataloader:
        images = [img.to(device) for img in images]

        processed_targets = []
        for t in targets:
            processed_targets.append({
                "boxes": t["boxes"].to(device),
                "labels": t["labels"].to(device),
                "image_id": t["image_id"].to(device),
                "area": t["area"].to(device),
                "iscrowd": t["iscrowd"].to(device),
            })

        loss_dict = model(images, processed_targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        epoch_loss += losses.item()

    return epoch_loss / max(len(dataloader), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="10pct")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--label-type", type=str, default="disease")
    parser.add_argument("--use-ssl", action="store_true")

    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)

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

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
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
    model.to(device)

    run_type = "ssl" if args.use_ssl else "baseline"

    history = {
        "run_type": run_type,
        "split": args.split,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "label_type": args.label_type,
        "device": str(device),
        "num_images": len(dataset),
        "label_map": dataset.label_to_id,
        "head_lr": args.head_lr,
        "backbone_lr": args.backbone_lr,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "init_mode": args.init_mode,
        "epoch_losses": []
    }

    print("=" * 60)
    print("TRAIN CONFIG")
    print("=" * 60)
    print(f"Run type               : {run_type}")
    print(f"Split                  : {args.split}")
    print(f"Epochs                 : {args.epochs}")
    print(f"Batch size             : {args.batch_size}")
    print(f"Label type             : {args.label_type}")
    print(f"Num images             : {len(dataset)}")
    print(f"Label map              : {dataset.label_to_id}")
    print(f"Head LR                : {args.head_lr}")
    print(f"Backbone LR            : {args.backbone_lr}")
    print(f"Freeze backbone epochs : {args.freeze_backbone_epochs}")
    print(f"Init mode              : {args.init_mode}")

    for epoch in range(args.epochs):
        if args.use_ssl:
            if args.freeze_backbone_epochs < 0:
                set_backbone_trainable(model, False)
                phase = "head_only_all_epochs"
            elif epoch < args.freeze_backbone_epochs:
                set_backbone_trainable(model, False)
                phase = "head_only"
            else:
                set_backbone_trainable(model, True)
                phase = "full_finetune"
        else:
            set_backbone_trainable(model, True)
            phase = "baseline_full_train"

        optimizer = build_optimizer(
            model=model,
            head_lr=args.head_lr,
            backbone_lr=args.backbone_lr
        )

        avg_loss = train_one_epoch(model, dataloader, optimizer, device)
        history["epoch_losses"].append(avg_loss)

        print(f"Epoch {epoch + 1}/{args.epochs} [{phase}] - Ortalama loss: {avg_loss:.4f}")

    ckpt_name = f"{run_type}_fasterrcnn_{args.label_type}_{args.split}.pth"
    ckpt_path = CHECKPOINTS_DETECTION_DIR / ckpt_name
    torch.save(model.state_dict(), ckpt_path)
    print(f"Model kaydedildi: {ckpt_path}")

    log_name = f"{run_type}_fasterrcnn_{args.label_type}_{args.split}.json"
    log_path = LOGS_DIR / log_name
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(f"Log kaydedildi: {log_path}")


if __name__ == "__main__":
    main()
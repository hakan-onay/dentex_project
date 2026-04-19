import json
from pathlib import Path
from typing import List, Dict, Optional

import cv2
import torch
from torch.utils.data import Dataset


def xywh_to_xyxy(bbox_xywh):
    x, y, w, h = bbox_xywh
    return [x, y, x + w, y + h]


class DentexDetectionDataset(Dataset):
    def __init__(
        self,
        samples: List[Dict],
        label_type: str = "disease",
        transforms=None
    ):
        self.samples = samples
        self.label_type = label_type
        self.transforms = transforms

        self.grouped_samples = self._group_by_image(self.samples)
        self.image_records = list(self.grouped_samples.values())

        self.label_to_id = self._build_label_map()

    def _group_by_image(self, samples: List[Dict]) -> Dict[str, Dict]:
        grouped = {}

        for sample in samples:
            image_path = sample["image_path"]

            if image_path not in grouped:
                grouped[image_path] = {
                    "image_id": sample["image_id"],
                    "file_name": sample["file_name"],
                    "image_path": sample["image_path"],
                    "width": sample["width"],
                    "height": sample["height"],
                    "annotations": []
                }

            grouped[image_path]["annotations"].append(sample)

        return grouped

    def _build_label_map(self) -> Dict[str, int]:
        labels = []

        for record in self.image_records:
            for ann in record["annotations"]:
                label = ann.get(self.label_type)
                if label is not None:
                    labels.append(str(label))

        unique_labels = sorted(set(labels))
        return {label: idx + 1 for idx, label in enumerate(unique_labels)}
        # 0 background için boş bırakılıyor

    def __len__(self):
        return len(self.image_records)

    def __getitem__(self, idx):
        record = self.image_records[idx]

        image = cv2.imread(record["image_path"])
        if image is None:
            raise FileNotFoundError(f"Görüntü okunamadı: {record['image_path']}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in record["annotations"]:
            bbox = ann["bbox_xywh"]
            label_value = ann.get(self.label_type)

            if bbox is None or label_value is None:
                continue

            boxes.append(xywh_to_xyxy(bbox))
            labels.append(self.label_to_id[str(label_value)])
            areas.append(float(ann["area"]) if ann["area"] is not None else bbox[2] * bbox[3])
            iscrowd.append(int(ann["iscrowd"]))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        image_id = torch.tensor([record["image_id"]], dtype=torch.int64)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
            "area": areas,
            "iscrowd": iscrowd,
            "file_name": record["file_name"],
            "image_path": record["image_path"],
        }

        return image, target


def load_split_json(split_json_path: Path) -> dict:
    with open(split_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def filter_samples_by_split(all_samples: List[Dict], split_json_path: Path) -> List[Dict]:
    split_data = load_split_json(split_json_path)
    selected_paths = {img["image_path"] for img in split_data["images"]}

    return [sample for sample in all_samples if sample["image_path"] in selected_paths]
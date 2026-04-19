from pathlib import Path
from typing import List

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config.paths import (
    TRAIN_UNLABELLED_XRAYS,
    TRAIN_QED_XRAYS,
    TRAIN_QE_XRAYS,
    TRAIN_QUADRANT_XRAYS,
)
from src.config.settings import IMAGE_EXTENSIONS


def list_images(image_dir: Path) -> List[Path]:
    image_paths = []
    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(image_dir.glob(f"*{ext}"))
    return sorted(image_paths)


class DentexSimSiamDataset(Dataset):
    def __init__(self, image_paths: List[Path], image_size: int = 224):
        self.image_paths = image_paths

        # Panorama için fazla agresif olmayan ama güçlü augmentations
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.3, contrast=0.3)
            ], p=0.8),
            transforms.RandomRotation(degrees=8),
            transforms.RandomAutocontrast(p=0.3),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")

        x1 = self.transform(image)
        x2 = self.transform(image)

        return x1, x2, str(image_path)


def build_ssl_image_list():
    quadrant = list_images(TRAIN_QUADRANT_XRAYS)
    qe = list_images(TRAIN_QE_XRAYS)
    qed = list_images(TRAIN_QED_XRAYS)
    unlabeled = list_images(TRAIN_UNLABELLED_XRAYS)

    all_images = sorted(set(quadrant + qe + qed + unlabeled))
    return all_images


if __name__ == "__main__":
    image_paths = build_ssl_image_list()
    dataset = DentexSimSiamDataset(image_paths)

    print(f"Toplam SSL görüntüsü: {len(dataset)}")
    x1, x2, path = dataset[0]
    print(f"View1 shape: {x1.shape}")
    print(f"View2 shape: {x2.shape}")
    print(f"İlk path: {path}")
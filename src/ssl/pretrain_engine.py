import json
import torch
from torch.utils.data import DataLoader

from src.ssl.pretrain_dataset import DentexSimSiamDataset, build_ssl_image_list
from src.ssl.simsiam_model import SimSiamResNet50
from src.config.paths import CHECKPOINTS_SSL_DIR, LOGS_DIR


def collate_fn(batch):
    x1, x2, paths = zip(*batch)
    x1 = torch.stack(x1)
    x2 = torch.stack(x2)
    return x1, x2, list(paths)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    image_paths = build_ssl_image_list()
    dataset = DentexSimSiamDataset(image_paths, image_size=224)

    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    model = SimSiamResNet50().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    num_epochs = 20
    history = {"epoch_losses": []}

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for x1, x2, _ in dataloader:
            x1 = x1.to(device)
            x2 = x2.to(device)

            loss = model(x1, x2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(len(dataloader), 1)
        history["epoch_losses"].append(avg_loss)
        print(f"Epoch {epoch + 1}/{num_epochs} - SSL loss: {avg_loss:.4f}")

    ckpt_path = CHECKPOINTS_SSL_DIR / "ssl_simsiam_resnet50.pth"
    torch.save(model.state_dict(), ckpt_path)
    print(f"SSL model kaydedildi: {ckpt_path}")

    log_path = LOGS_DIR / "ssl_simsiam_resnet50.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"SSL log kaydedildi: {log_path}")


if __name__ == "__main__":
    main()
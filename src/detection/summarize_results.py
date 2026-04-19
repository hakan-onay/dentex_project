import json
from pathlib import Path

from src.config.paths import LOGS_DIR


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    log_files = sorted(LOGS_DIR.glob("baseline_fasterrcnn_disease_*.json"))

    if not log_files:
        print("Log dosyası bulunamadı.")
        return

    print("=" * 90)
    print(f"{'Split':<10} {'Num Images':<12} {'Epochs':<8} {'Final Loss':<12} {'Best Loss':<12}")
    print("=" * 90)

    for log_file in log_files:
        data = load_json(log_file)

        split = data["split"]
        num_images = data["num_images"]
        epochs = data["epochs"]
        losses = data["epoch_losses"]

        final_loss = losses[-1]
        best_loss = min(losses)

        print(f"{split:<10} {num_images:<12} {epochs:<8} {final_loss:<12.4f} {best_loss:<12.4f}")


if __name__ == "__main__":
    main()
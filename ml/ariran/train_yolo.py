"""Kaggle Free GPU Training Script for Aríran (Ọ̀pẹ̀lẹ̀ Shell Detector).

Usage inside a Kaggle Notebook (GPU T4 x2, Internet ON):
    !git clone https://github.com/Adejorooluwatobi/odu_ai.git
    %cd odu_ai
    !pip install -q ultralytics huggingface_hub
    !python ml/ariran/train_yolo.py --data ml/ariran/dataset_template.yaml --epochs 80

Auto-uploads the best weights (`best.pt`) to your private Hugging Face repo if
`HF_TOKEN` and `HF_ARIRAN_REPO` environment variables are set.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Aríran YOLO shell detector on Kaggle.")
    parser.add_argument("--data", required=True, help="Path to YOLO dataset yaml.")
    parser.add_argument("--base-model", default="yolo11n.pt", help="Base YOLO checkpoint.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="ml/runs/ariran")
    parser.add_argument("--name", default="ariran_v1")
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore[import-not-found]

    model = YOLO(args.base_model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        # Mild lighting/scale augmentations without flipping left/right meaning arbitrarily
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        degrees=12.0,
        scale=0.35,
        fliplr=0.0,  # Preserve physical Right vs. Left column orientation!
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Training complete. Best weights saved to: {best_weights}")

    hf_token = os.getenv("HF_TOKEN")
    hf_repo = os.getenv("HF_ARIRAN_REPO")
    if hf_token and hf_repo and best_weights.exists():
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi(token=hf_token)
        api.upload_file(
            path_or_fileobj=str(best_weights),
            path_in_repo=f"{args.name}/best.pt",
            repo_id=hf_repo,
            repo_type="model",
        )
        print(f"Uploaded {best_weights.name} to Hugging Face repo: {hf_repo}")


if __name__ == "__main__":
    main()

import argparse
import os

import torch
from torch.utils.data import DataLoader

from mri_recon.data import ClassificationVolumeDataset
from mri_recon.models import Classifier3D
from mri_recon.training import train_classification
from mri_recon.utils.visualization import plot_training_curves


def main():
    parser = argparse.ArgumentParser(description="Train 3D CNN for neurological disorder classification")
    parser.add_argument("--train_root", required=True)
    parser.add_argument("--val_root", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_dir", default="./experiments/cls_3dcnn")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ClassificationVolumeDataset(args.train_root)
    val_ds = ClassificationVolumeDataset(args.val_root, class_names=train_ds.class_names)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = Classifier3D(num_classes=len(train_ds.class_names), base_ch=32)

    history = train_classification(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_classes=len(train_ds.class_names),
        epochs=args.epochs,
        lr=args.lr,
        save_dir=args.save_dir,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    plot_training_curves(history, os.path.join(args.save_dir, "training_curves.png"), title="Classification Training Curves")


if __name__ == "__main__":
    main()



import argparse
import os

import torch
from torch.utils.data import DataLoader

from mri_recon.data import ReconstructionVolumeDataset
from mri_recon.models import UNet3D
from mri_recon.training import train_reconstruction
from mri_recon.utils.visualization import plot_training_curves


def main():
    parser = argparse.ArgumentParser(description="Train 3D U-Net for MRI reconstruction")
    parser.add_argument("--train_root", required=True)
    parser.add_argument("--val_root", required=True)
    parser.add_argument("--target_train_root", default=None, help="Optional GT root for train")
    parser.add_argument("--target_val_root", default=None, help="Optional GT root for val")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_dir", default="./experiments/recon_unet3d")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ReconstructionVolumeDataset(args.train_root, target_root=args.target_train_root)
    val_ds = ReconstructionVolumeDataset(args.val_root, target_root=args.target_val_root)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    model = UNet3D(in_channels=1, out_channels=1, base_ch=32)

    history = train_reconstruction(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        save_dir=args.save_dir,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    plot_training_curves(history, os.path.join(args.save_dir, "training_curves.png"), title="Reconstruction Training Curves")


if __name__ == "__main__":
    main()



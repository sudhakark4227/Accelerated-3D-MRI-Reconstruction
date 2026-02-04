# Accelerated 3D MRI Reconstruction and Neurological Disorder Screening

This project provides a complete PyTorch-based pipeline and a Flask web interface for:

- Converting multiple 2D MRI slices into a single 3D MRI volume (OpenCV/NumPy)
- Accelerated 3D MRI reconstruction using a 3D U-Net
- Neurological disorder screening (e.g., Alzheimer’s, Parkinson’s) using a 3D CNN classifier
- Evaluation: PSNR/SSIM for reconstruction; Accuracy/F1 for classification
- Visualization: slice views, side-by-side comparisons, and training curves

## Project Structure

```
ML-MRI/
├─ mri_recon/
│  ├─ data/
│  ├─ models/
│  ├─ training/
│  └─ utils/
├─ app/
│  ├─ templates/
│  └─ static/
├─ scripts/
└─ README.md
```

## Installation

1) Create a Python 3.10+ virtual environment
2) Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation

- Place 2D MRI slices (PNG/JPG) in a directory per study/volume. Filenames should sort in the slice order (e.g., slice_001.png ... slice_128.png). Natural/lexicographic sorting is supported.
- Use `scripts/prepare_dataset.py` to structure data for training (reconstruction/classification). See in-file usage for arguments.

## Training

Reconstruction (3D U-Net):
```bash
python scripts/run_reconstruction_training.py \
  --train_root E:/data/recon/train \
  --val_root E:/data/recon/val \
  --save_dir E:/experiments/recon_unet3d
```

Classification (3D CNN):
```bash
python scripts/run_classification_training.py \
  --train_root E:/data/cls/train \
  --val_root E:/data/cls/val \
  --save_dir E:/experiments/cls_3dcnn
```

Both scripts will save checkpoints, logs, and training curves to `--save_dir`.

## Web App

Run the Flask app:
```bash
python app/app.py --checkpoint_recon E:/experiments/recon_unet3d/best.pt \
                  --checkpoint_cls   E:/experiments/cls_3dcnn/best.pt
```

Then open `http://127.0.0.1:5000`. Upload a ZIP of 2D slices. The app will:
- Stack slices to a 3D volume
- Run reconstruction
- Run classification
- Display input/reconstructed slices and the predicted class

If checkpoints are not provided, models will run uninitialized (random weights) and results will be non-diagnostic—intended for smoke testing only.

## Evaluation Metrics

- Reconstruction: PSNR, SSIM (implemented in `mri_recon/utils/metrics.py`)
- Classification: Accuracy, Precision, Recall, F1 (macro)

## Notes

- This repository is a reference implementation with clear, modular code intended for adaptation to your dataset and research goals.
- Ensure you have appropriate clinical approvals and anonymization for any medical data.



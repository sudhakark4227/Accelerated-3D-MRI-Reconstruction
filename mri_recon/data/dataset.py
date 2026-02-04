import os
from typing import Optional, Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset

from .stack_slices import stack_slices_to_volume, list_image_paths


class ReconstructionVolumeDataset(Dataset):
    """
    Expects a directory structure:
    root/
      sample_1/  # input undersampled or low-quality slices
      sample_1_gt/  # matching ground truth slices
      sample_2/
      sample_2_gt/

    Alternatively, provide two roots: input_root and target_root with matching folder names.
    """

    def __init__(
        self,
        input_root: str,
        target_root: Optional[str] = None,
        resize_to: Optional[Tuple[int, int]] = (192, 192),
        normalize: bool = True,
    ) -> None:
        self.input_root = input_root
        self.target_root = target_root
        self.resize_to = resize_to
        self.normalize = normalize

        self.sample_dirs: List[str] = []
        for name in os.listdir(self.input_root):
            p = os.path.join(self.input_root, name)
            if os.path.isdir(p):
                self.sample_dirs.append(name)
        self.sample_dirs.sort()

        if self.target_root is not None:
            # ensure targets exist
            self.target_dirs = [name for name in self.sample_dirs if os.path.isdir(os.path.join(self.target_root, name))]
        else:
            self.target_dirs = []

    def __len__(self) -> int:
        return len(self.sample_dirs)

    def __getitem__(self, idx: int):
        name = self.sample_dirs[idx]
        in_dir = os.path.join(self.input_root, name)
        vol_in = stack_slices_to_volume(in_dir, resize_to=self.resize_to, normalize=self.normalize)  # (D,H,W)

        if self.target_root is not None and name in self.target_dirs:
            gt_dir = os.path.join(self.target_root, name)
            vol_gt = stack_slices_to_volume(gt_dir, resize_to=self.resize_to, normalize=self.normalize)
        else:
            vol_gt = vol_in.copy()

        # Convert to torch tensors with channel-first: (C=1, D, H, W)
        x = torch.from_numpy(vol_in[None, ...])
        y = torch.from_numpy(vol_gt[None, ...])
        return x.float(), y.float(), name


class ClassificationVolumeDataset(Dataset):
    """
    Expects directory structure:
    root/
      Alzheimer/  # class dir
        case_A/  # 2D slices here
        case_B/
      Parkinson/
        case_C/
      Control/

    Each case dir contains 2D slices. The dataset stacks them into a 3D volume.
    """

    def __init__(
        self,
        root: str,
        resize_to: Optional[Tuple[int, int]] = (192, 192),
        normalize: bool = True,
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.root = root
        self.resize_to = resize_to
        self.normalize = normalize

        if class_names is None:
            self.class_names = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
            self.class_names.sort()
        else:
            self.class_names = class_names

        self.index: List[Tuple[str, int]] = []
        for ci, c in enumerate(self.class_names):
            class_dir = os.path.join(root, c)
            for case_name in os.listdir(class_dir):
                case_dir = os.path.join(class_dir, case_name)
                if os.path.isdir(case_dir) and len(list_image_paths(case_dir)) > 0:
                    self.index.append((case_dir, ci))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        case_dir, label = self.index[idx]
        vol = stack_slices_to_volume(case_dir, resize_to=self.resize_to, normalize=self.normalize)  # (D,H,W)
        x = torch.from_numpy(vol[None, ...]).float()  # (1,D,H,W)
        y = torch.tensor(label, dtype=torch.long)
        return x, y, case_dir



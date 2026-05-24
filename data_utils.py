import numpy as np
import os
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset
from ptflops import get_model_complexity_info
from torchprofile import profile_macs
from thop import profile
from calflops import calculate_flops
import torch


def get_train_transforms(config):
    """
    Maximized augmentations for the <0.1 GFLOP MicroYOLO model.
    Since the model is tiny, it needs heavy regularization to prevent overfitting.
    """
    return A.Compose(
        [
            A.LongestMaxSize(max_size=config.IMG_SIZE),
            A.PadIfNeeded(
                min_height=config.IMG_SIZE,
                min_width=config.IMG_SIZE,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=config.IGNORE_INDEX,
            ),
            A.Affine(
                translate_percent={"x": 0.3, "y": 0.3},
                scale=(0.7, 1.3),
                rotate=(-45, 45),
                p=0.5,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=config.IGNORE_INDEX,
            ),
            A.HorizontalFlip(p=0.5),
            A.OneOf(
                [
                    A.GaussNoise(p=1.0),
                    A.ISONoise(p=1.0),
                    A.PixelDropout(dropout_prob=0.1, p=1.0),
                ],
                p=0.4,
            ),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=3, p=1.0),
                    A.MedianBlur(blur_limit=3, p=1.0),
                    A.GaussianBlur(blur_limit=3, p=1.0),
                ],
                p=0.3,
            ),
            A.ImageCompression(quality_range=(50, 95), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.2
            ),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(8, 32),
                hole_width_range=(8, 32),
                fill_mask=config.IGNORE_INDEX,
                p=0.3,
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def get_val_transforms(config):
    """
    Validation transforms designed to simulate the final corrupted test set.
    We apply a blended OneOf probability so the model is continuously evaluated
    on its robustness to the exact corruptions the graders will use.
    """
    return A.Compose(
        [
            A.LongestMaxSize(max_size=config.IMG_SIZE),
            A.PadIfNeeded(
                min_height=config.IMG_SIZE,
                min_width=config.IMG_SIZE,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=config.IGNORE_INDEX,
            ),
            A.OneOf(
                [
                    A.GaussNoise(p=1.0),
                    A.ISONoise(p=1.0),
                    A.PixelDropout(dropout_prob=0.01, p=1.0),
                    A.MotionBlur(blur_limit=3, p=1.0),
                    A.ImageCompression(quality_range=(60, 80), p=1.0),
                ],
                p=0.5,
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


class VOCSegmentationDataset(Dataset):
    def __init__(self, root_dir, image_set="train", config=None):
        self.root_dir = root_dir
        self.image_set = image_set
        if image_set == "train":
            self.transforms = get_train_transforms(config)
        else:
            self.transforms = get_val_transforms(config)
        self.config = config

        split_file = os.path.join(
            root_dir, "ImageSets", "Segmentation", f"{image_set}.txt"
        )
        if not os.path.exists(split_file):
            raise FileNotFoundError(
                f"Cannot find {split_file}. Ensure VOC2012 data is structured correctly."
            )

        with open(split_file, "r") as f:
            self.images = [line.strip() for line in f.readlines()]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_id = self.images[idx]

        img_path = os.path.join(self.root_dir, "JPEGImages", f"{img_id}.jpg")
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask_path = os.path.join(self.root_dir, "SegmentationClass", f"{img_id}.png")
        mask = Image.open(mask_path)
        mask = np.array(mask, dtype=np.uint8)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask.long()


def calculate_model_flops_ptflops(model, input_size=(3, 300, 300), p=True):
    """Calculate FLOPs and parameters for the model"""
    macs, params = get_model_complexity_info(
        model,
        input_size,  # Use (C, H, W) instead of (1, C, H, W)
        as_strings=False,
        print_per_layer_stat=False,
        verbose=False,
    )
    mmacs = macs / 1_000_000
    gflops = (macs * 2) / 1_000_000_000
    if p:
        print(f"Model MMACs: {mmacs:.4f}")
        print(f"Model parameters: {params:,}")
        print(f"Model GFLOPs: {gflops:.4f} GFLOPs")
    return (mmacs, params, gflops)


def calculate_model_flops_torchprofile(model, input_size=(3, 300, 300), p=True):
    macs = profile_macs(model, (torch.randn(1, *input_size),))
    params = sum(p.numel() for p in model.parameters())
    mmacs = macs / 1_000_000
    gflops = (macs * 2) / 1_000_000_000
    if p:
        print(f"Model MMACs: {mmacs:.4f}")
        print(f"Model parameters: {params:,}")
        print(f"Model GFLOPs: {gflops:.4f} GFLOPs")
    return (mmacs, params, gflops)


def calculate_model_flops_thop(model, input_size=(3, 300, 300), p=True):
    device = next(model.parameters()).device
    input_tensor = torch.randn(1, *input_size).to(device)
    macs, params = profile(model, inputs=(input_tensor,), verbose=False)
    mmacs = macs / 1_000_000
    gflops = (macs * 2) / 1_000_000_000
    if p:
        print(f"Model MMACs: {mmacs:.4f}")
        print(f"Model parameters: {params:,}")
        print(f"Model GFLOPs: {gflops:.4f} GFLOPs")
    return (mmacs, params, gflops)


def calculate_model_flops_calflops(model, input_size=(3, 300, 300), p=True):
    (flops, macs, params) = calculate_flops(
        model=model,
        input_shape=(1, *input_size),
        output_as_string=False,
        output_precision=4,
        print_detailed=False,
        print_results=False,
    )
    gflops = flops / 1_000_000_000
    mmacs = macs / 1_000_000
    if p:
        print(f"Model MMACs: {mmacs:.4f}")
        print(f"Model parameters: {params:,}")
        print(f"Model GFLOPs: {gflops:.4f} GFLOPs")
    return (mmacs, params, gflops)

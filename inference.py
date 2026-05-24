import os
import argparse
import cv2
import numpy as np
import torch
from pathlib import Path
import math
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from tqdm import tqdm


class ECABlock(nn.Module):
    def __init__(self, channels, b=1, gamma=2):
        super().__init__()
        kernel_size = int(abs((math.log(channels, 2) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        v = self.avg_pool(x)
        v = v.squeeze(-1).squeeze(-1).unsqueeze(1)
        v = self.conv(v)
        v = v.squeeze(1).unsqueeze(-1).unsqueeze(-1)
        return x * self.sigmoid(v)


class UltraLightConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.stride = stride

        # groups = max(1, in_ch // 4)
        groups = 1
        target_groups = max(1, in_ch // 4)
        for g in range(target_groups, 0, -1):
            if in_ch % g == 0 and out_ch % g == 0:
                groups = g
                break

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )

        if stride == 1 and in_ch == out_ch:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(
                in_ch, out_ch, kernel_size=1, stride=stride, bias=False
            )
            self.skip_bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        out = self.conv(x)
        if hasattr(self, "skip"):
            out = out + self.skip_bn(self.skip(x))
        return out


class NanoSeg(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, stride=16, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.Hardswish(inplace=True),
        )

        self.bottleneck = nn.Sequential(
            UltraLightConv(4, 8, stride=2),
            UltraLightConv(8, 12, stride=1),
            ECABlock(12),
        )

        self.head = nn.Conv2d(12, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.bottleneck(x)
        x = self.head(x)

        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        """Minimal deploy mode for consistency"""
        pass


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    model = NanoSeg(num_classes=21)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True),
        strict=False,
    )
    model.to(device)
    model.switch_to_deploy()
    model.eval()
    return model


def preprocess_image(image_path, img_size=300):
    """Preprocess single image for inference"""
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_shape = image.shape  # Store original shape

    transforms = [
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size,
            min_width=img_size,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=255,
        ),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        A.ToTensorV2(),
    ]
    transform = A.Compose(transforms)
    image = transform(image=image)["image"]

    return image.unsqueeze(0), original_shape


def postprocess_mask(mask_tensor, original_shape, img_size=300):
    """Convert model output to binary mask"""
    if mask_tensor.dim() == 3:
        mask_tensor = torch.argmax(mask_tensor, dim=0)
    elif mask_tensor.dim() == 4:
        mask_tensor = torch.argmax(mask_tensor, dim=1).squeeze(0)

    binary_mask = (mask_tensor > 0).cpu().numpy().astype(np.uint8) * 255

    orig_h, orig_w = original_shape[:2]
    aspect_ratio = orig_w / orig_h

    if aspect_ratio > 1:
        valid_h = int(img_size / aspect_ratio)
        valid_w = img_size
        start_y = (img_size - valid_h) // 2
        start_x = 0
    else:
        valid_h = img_size
        valid_w = int(img_size * aspect_ratio)
        start_y = 0
        start_x = (img_size - valid_w) // 2

    cropped_mask = binary_mask[start_y : start_y + valid_h, start_x : start_x + valid_w]

    final_mask = cv2.resize(
        cropped_mask,
        (orig_w, orig_h),
        interpolation=cv2.INTER_NEAREST,
    )

    return final_mask


def inference_single_image(model, image_path, device):
    """Run inference on single image"""
    original_image = cv2.imread(image_path)
    original_shape = original_image.shape

    input_tensor, original_shape = preprocess_image(image_path)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        output = model(input_tensor)

    binary_mask = postprocess_mask(output, original_shape)

    return binary_mask


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with trained segmentation model"
    )
    parser.add_argument(
        "--in_dir", type=str, required=True, help="Path to input test images directory"
    )
    parser.add_argument(
        "--out_dir", type=str, required=True, help="Path to output directory"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model.pth",  # models/weights/NanoSeg.pth
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--img_size", type=int, default=300, help="Input image size for model"
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        print("Please train the model first or specify correct checkpoint path")
        return

    model = load_model(args.checkpoint, device)
    print(f"Model loaded from {args.checkpoint}")

    os.makedirs(args.out_dir, exist_ok=True)

    input_dir = Path(args.in_dir)
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    image_files = [
        f for f in input_dir.iterdir() if f.suffix.lower() in image_extensions
    ]

    print(f"Found {len(image_files)} images in {args.in_dir}")

    for image_path in tqdm(image_files):
        try:
            binary_mask = inference_single_image(model, str(image_path), device)

            output_path = Path(args.out_dir) / f"{image_path.stem}.png"
            cv2.imwrite(str(output_path), binary_mask)

        except Exception as e:
            print(f"Error processing {image_path.name}: {str(e)}")
            continue

    print(f"Inference complete! Results saved to {args.out_dir}")
    print("Output masks are binary (black=background, white=foreground)")


if __name__ == "__main__":
    main()

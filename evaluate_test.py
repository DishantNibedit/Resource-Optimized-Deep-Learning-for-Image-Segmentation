import os
import torch
import numpy as np
import cv2
from torch.utils.data import DataLoader
from data_utils import (
    VOCSegmentationDataset,
    get_val_transforms,
    calculate_model_flops_thop,
)
from train_utils import BinaryClassDiceScore
from models import NanoSeg as Model
from tqdm import tqdm


class Config:
    IMG_SIZE = 300
    IGNORE_INDEX = 255


class VOCTestDataset(VOCSegmentationDataset):
    def __init__(self, root_dir, config=None):
        self.root_dir = root_dir
        self.config = config
        self.transforms = get_val_transforms(config)

        jpeg_dir = os.path.join(root_dir, "JPEGImages")
        if not os.path.exists(jpeg_dir):
            raise FileNotFoundError(
                f"Cannot find {jpeg_dir}. Ensure VOC2012_test data is structured correctly."
            )

        self.images = [
            f.split(".")[0]
            for f in os.listdir(jpeg_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        self.images.sort()

    def __getitem__(self, idx):
        img_id = self.images[idx]

        img_path = os.path.join(self.root_dir, "JPEGImages", f"{img_id}.jpg")
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask_path = os.path.join(self.root_dir, "SegmentationClass", f"{img_id}.png")
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = np.array(mask, dtype=np.uint8)
        else:
            print(f"Warning: No ground truth mask found for {img_id}, using dummy mask")
            mask = np.zeros((300, 300), dtype=np.uint8)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask, img_id

    def __len__(self):
        return len(self.images)


def load_model(checkpoint_path, device):
    model = Model(num_classes=21)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True),
        strict=False,
    )
    model.to(device)
    model.switch_to_deploy()
    model.eval()
    return model


def visualize_test_samples(
    model, test_dataset, device, num_samples=20, save_dir="./test_visualizations"
):
    import random
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)
    print(f"Saving test visualizations to: {save_dir}")
    model.eval()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    total_samples = len(test_dataset)
    random_indices = random.sample(
        range(total_samples), min(num_samples, total_samples)
    )

    print(
        f"Randomly selected {len(random_indices)} samples from {total_samples} test images"
    )

    with torch.no_grad():
        for idx, sample_idx in enumerate(random_indices):
            image, mask, img_id = test_dataset[sample_idx]
            image_batch = image.unsqueeze(0).to(device)

            output = model(image_batch)
            pred = torch.argmax(output, dim=1).squeeze(0).cpu()

            image_np = image.permute(1, 2, 0).numpy()
            image_np = image_np * std + mean
            image_np = np.clip(image_np, 0, 1)

            pred_np = pred.numpy()
            mask_np = mask.numpy()

            binary_pred = (pred_np > 0).astype(np.uint8) * 255
            binary_mask = (mask_np > 0).astype(np.uint8) * 255

            _, axes = plt.subplots(1, 4, figsize=(20, 5))

            axes[0].imshow(image_np)
            axes[0].set_title(f"Test Image #{img_id}")
            axes[0].axis("off")

            axes[1].imshow(binary_mask, cmap="gray", vmin=0, vmax=255)
            axes[1].set_title("Ground Truth Mask (Binary)")
            axes[1].axis("off")

            axes[2].imshow(binary_pred, cmap="gray", vmin=0, vmax=255)
            axes[2].set_title("Predicted Mask (Binary)")
            axes[2].axis("off")

            overlay = image_np.copy()
            mask_alpha = 0.3
            mask_region = binary_pred > 0
            overlay[mask_region] = (
                overlay[mask_region] * (1 - mask_alpha)
                + np.array([0, 255, 0]) / 255.0 * mask_alpha
            )

            axes[3].imshow(overlay)
            axes[3].set_title("Prediction Overlay")
            axes[3].axis("off")

            plt.tight_layout()
            save_path = os.path.join(save_dir, f"test_sample_{img_id}.png")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()

    print(f"Test visualizations saved to: {save_dir}")


def calculate_dice_score(model, dataloader, device):
    dice_metric = BinaryClassDiceScore(ignore_index=255).to(device)
    dice_metric.reset()

    total_samples = 0
    processed_samples = 0

    with torch.no_grad():
        for images, masks, img_ids in tqdm(dataloader, desc="Calculating Dice score"):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            dice_metric.update(outputs, masks)

            processed_samples += len(img_ids)
            total_samples += len(img_ids)

    avg_dice = dice_metric.compute().item()

    return {
        "total_samples": total_samples,
        "processed_samples": processed_samples,
        "avg_dice": avg_dice,
        "model_gflops": calculate_model_flops_thop(model)[2] if model else 0,
    }


def save_predictions(model, dataloader, device, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        for images, img_ids in tqdm(dataloader, desc="Saving predictions"):
            images = images.to(device)
            outputs = model(images)

            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            for i, img_id in enumerate(img_ids):
                pred_mask = preds[i]

                binary_mask = (pred_mask > 0).astype(np.uint8) * 255

                original_size = (300, 300)

                if binary_mask.shape != original_size:
                    binary_mask = cv2.resize(
                        binary_mask, original_size, interpolation=cv2.INTER_NEAREST
                    )

                output_path = os.path.join(output_dir, f"{img_id}.png")
                cv2.imwrite(output_path, binary_mask)

    print(f"Predictions saved to {output_dir}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test_dir",
        type=str,
        default="VOC2012_test",
        help="Path to VOC2012 test directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/weights/NanoSeg.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="test_visualizations",
        help="Directory to save test visualizations",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for inference"
    )

    args = parser.parse_args()
    config = Config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        print("Please train the model first or specify correct checkpoint path")
        return

    model = load_model(args.checkpoint, device)
    print(f"Model loaded from {args.checkpoint}")

    mmacs, params, gflops = calculate_model_flops_thop(model)
    print(f"Model GFLOPs: {gflops:.4f}")
    print(f"Model parameters: {params:,}")

    try:
        test_dataset = VOCTestDataset(args.test_dir, config=config)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        print(f"Test dataset loaded: {len(test_dataset)} images")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure VOC2012_test directory exists with proper structure:")
        print("VOC2012_test/")
        print("├── JPEGImages/")
        print("│   ├── 000001.jpg")
        print("│   ├── 000002.jpg")
        print("│   └── ...")
        return

    visualize_test_samples(
        model,
        test_dataset,
        device,
        num_samples=len(test_dataset),
        save_dir=args.output_dir,
    )

    stats = calculate_dice_score(model, test_loader, device)

    print("\n" + "=" * 50)
    print("TEST SET INFERENCE RESULTS")
    print("=" * 50)
    print(f"Total images processed: {stats['total_samples']}")
    print(f"Average Dice Score: {stats['avg_dice']:.4f}")
    print(f"Model GFLOPs: {stats['model_gflops']:.4f}")

    if stats["model_gflops"] > 0:
        dice_gflops_ratio = stats["avg_dice"] / stats["model_gflops"]
        print(f"Dice/GFLOPs ratio: {dice_gflops_ratio:.2f}")

    print(f"Test visualizations saved to: {args.output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()

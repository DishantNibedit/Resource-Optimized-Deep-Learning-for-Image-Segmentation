import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
import matplotlib.pyplot as plt
import wandb
from torchmetrics import Metric


voc_colors = [
    [0, 0, 0],  # background - black
    [128, 0, 0],  # aeroplanes - dark red
    [0, 128, 0],  # bicycle - dark green
    [128, 128, 0],  # bird - olive
    [0, 0, 128],  # boat - dark blue
    [128, 0, 128],  # bottle - purple
    [0, 128, 128],  # bus - teal
    [128, 128, 128],  # car - gray
    [64, 0, 0],  # cat - maroon
    [192, 0, 0],  # chair - red
    [64, 128, 0],  # cow - lime
    [192, 128, 0],  # dining table - orange
    [64, 0, 128],  # dog - navy
    [192, 0, 128],  # horse - magenta
    [64, 128, 128],  # motorbike - aqua
    [192, 128, 128],  # person - light gray
    [0, 64, 0],  # potted plant - green
    [128, 64, 0],  # sheep - brown
    [0, 192, 0],  # sofa - bright green
    [128, 192, 0],  # train - yellow
    [0, 64, 128],  # tv/monitor - blue
]


def create_colored_map(seg_map, config):
    colored = np.zeros((seg_map.shape[0], seg_map.shape[1], 3), dtype=np.uint8)
    if config.NUM_CLASSES == 1:
        colored[seg_map == 1] = voc_colors[1]
    else:
        for class_id in range(config.NUM_CLASSES):
            colored[seg_map == class_id] = voc_colors[class_id]
    return colored


def visualize_random_validation_samples(
    model, val_dataset, config, device, num_samples=20, save_dir="./temp_visualizations"
):
    """Save random validation samples with segmentation predictions to a temporary folder"""
    os.makedirs(save_dir, exist_ok=True)
    print(f"Saving visualizations to: {save_dir}")
    model.eval()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    total_samples = len(val_dataset)
    random_indices = random.sample(
        range(total_samples), min(num_samples, total_samples)
    )

    print(
        f"Randomly selected {len(random_indices)} samples from {total_samples} validation images"
    )

    with torch.no_grad():
        for idx, sample_idx in enumerate(random_indices):
            image, mask = val_dataset[sample_idx]
            image_batch = image.unsqueeze(0).to(device)

            output = model(image_batch)
            if config.NUM_CLASSES == 1:
                pred = (torch.sigmoid(output) > 0.5).squeeze().cpu().float()
            else:
                pred = torch.argmax(output, dim=1).squeeze(0).cpu()

            image_np = image.permute(1, 2, 0).numpy()
            image_np = image_np * std + mean
            image_np = np.clip(image_np, 0, 1)

            mask_np = mask.numpy()
            pred_np = pred.numpy()

            colored_mask = create_colored_map(mask_np, config)
            colored_pred = create_colored_map(pred_np, config)

            _, axes = plt.subplots(2, 2, figsize=(12, 10))

            axes[0, 0].imshow(image_np)
            axes[0, 0].set_title(f"Validation Image #{sample_idx}")
            axes[0, 0].axis("off")

            axes[0, 1].imshow(colored_mask)
            axes[0, 1].set_title("Ground Truth Mask")
            axes[0, 1].axis("off")

            axes[1, 0].imshow(colored_pred)
            axes[1, 0].set_title("Predicted Mask")
            axes[1, 0].axis("off")

            overlay = image_np.copy()
            mask_alpha = 0.3
            if config.NUM_CLASSES == 1:
                mask_region = pred_np == 1
                overlay[mask_region] = (
                    overlay[mask_region] * (1 - mask_alpha)
                    + np.array([0, 255, 0]) / 255.0 * mask_alpha
                )
            else:
                for class_id in range(1, config.NUM_CLASSES):
                    mask_region = pred_np == class_id
                    overlay[mask_region] = (
                        overlay[mask_region] * (1 - mask_alpha)
                        + np.array(voc_colors[class_id]) / 255.0 * mask_alpha
                    )

            axes[1, 1].imshow(overlay)
            axes[1, 1].set_title("Prediction Overlay")
            axes[1, 1].axis("off")

            plt.tight_layout()

            save_path = os.path.join(save_dir, f"val_sample_{sample_idx:04d}.png")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

            wandb.log(
                {
                    f"validation_sample_{sample_idx:04d}": wandb.Image(
                        save_path,
                        caption=f"Validation Sample #{sample_idx} - Image, Ground Truth, Prediction, Overlay",
                    )
                }
            )

            plt.close()

    print(f"\nVisualization complete! Check the folder: {save_dir}")


class BinaryClassDiceScore(Metric):
    """
    A robust, custom Dice Score metric built explicitly for the PASCAL VOC competition.
    - Handles [Batch, Height, Width] tensors natively.
    - Explicitly drops the `ignore_index` (255) pixels so they don't boost background score.
    - Calculates the true Macro-Average across all specified classes.
    """

    full_state_update = False

    def __init__(self, num_classes=2, ignore_index=255, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = 2
        self.ignore_index = ignore_index

        self.add_state("intersection", default=torch.zeros(2), dist_reduce_fx="sum")
        self.add_state("union", default=torch.zeros(2), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """
        Treats all indices > 0 as 1 for binary mask evaluation.
        """
        if preds.shape[1] == 1:
            preds = preds.squeeze(1) if preds.dim() == 4 else preds
            preds = torch.sigmoid(preds) > 0.5
        else:
            preds = torch.argmax(preds, dim=1) > 0

        valid_mask = target != self.ignore_index

        valid_preds = preds[valid_mask].long()
        valid_target = (target[valid_mask] > 0).long()

        if valid_preds.numel() == 0:
            return

        preds_one_hot = F.one_hot(valid_preds, num_classes=2).float()
        target_one_hot = F.one_hot(valid_target, num_classes=2).float()

        self.intersection += torch.sum(preds_one_hot * target_one_hot, dim=0)
        self.union += torch.sum(preds_one_hot, dim=0) + torch.sum(target_one_hot, dim=0)

    def compute(self):
        smooth = 1e-6
        dice_per_class = (2.0 * self.intersection + smooth) / (self.union + smooth)
        return dice_per_class.mean()


class FocalDiceLoss(nn.Module):
    def __init__(
        self, num_classes, alpha=0.25, gamma=2.0, weight=None, ignore_index=255
    ):
        super().__init__()
        self.num_classes = 2
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

        if weight is not None:
            if weight.numel() > 2:
                bg_w = weight[0]
                fg_w = weight[1:].mean()
                weight = torch.stack([bg_w, fg_w])

        self.ce_loss = nn.CrossEntropyLoss(
            weight=weight, ignore_index=ignore_index, reduction="none"
        )

    def _calculate_single_loss(self, logits, targets):
        if logits.shape[1] > 2:
            bg_logits = logits[:, 0:1, :, :]
            fg_logits = torch.logsumexp(logits[:, 1:, :, :], dim=1, keepdim=True)
            logits = torch.cat([bg_logits, fg_logits], dim=1)

        binary_targets = targets.clone()
        mask = (targets > 0) & (targets != self.ignore_index)
        binary_targets[mask] = 1

        ce_loss = self.ce_loss(logits, binary_targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()

        probs = F.softmax(logits, dim=1)
        valid_mask = (binary_targets != self.ignore_index).unsqueeze(1)

        safe_targets = binary_targets.clone()
        safe_targets[binary_targets == self.ignore_index] = 0

        targets_one_hot = (
            F.one_hot(safe_targets, num_classes=2).permute(0, 3, 1, 2).float()
        )

        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        smooth = 1e-6
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(targets_one_hot, dim=dims)
        dice_score = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = (1.0 - dice_score).mean()

        return focal_loss + dice_loss

    def forward(self, logits, targets):
        if isinstance(logits, (tuple, list)):
            main_loss = self._calculate_single_loss(logits[0], targets)
            aux_loss = 0
            for aux_logits in logits[1:]:
                aux_loss += self._calculate_single_loss(aux_logits, targets)
            return main_loss + 0.4 * aux_loss
        return self._calculate_single_loss(logits, targets)


class KDFocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.5, num_classes=21, weight=None, ignore_index=255):
        super().__init__()
        self.alpha = alpha
        self.hard_criterion = FocalDiceLoss(
            num_classes=num_classes, weight=weight, ignore_index=ignore_index
        )
        self.ignore_index = ignore_index

    def forward(self, student_logits, teacher_logits, labels):
        hard_loss = self.hard_criterion(student_logits, labels)

        mask = labels != self.ignore_index

        if student_logits.dim() == 4 and student_logits.shape[1] > 1:
            s_class_0 = student_logits[:, 0:1, :, :]
            s_foreground = torch.logsumexp(
                student_logits[:, 1:, :, :], dim=1, keepdim=True
            )
            s_binary = torch.cat([s_foreground, s_class_0], dim=1)
            s_l = s_binary[:, 0:1, :, :].squeeze(1)

            t_class_0 = teacher_logits[:, 0:1, :, :]
            t_foreground = torch.logsumexp(
                teacher_logits[:, 1:, :, :], dim=1, keepdim=True
            )
            t_binary = torch.cat([t_foreground, t_class_0], dim=1)
            t_l = t_binary[:, 0:1, :, :].squeeze(1)
        else:
            if student_logits.dim() == 4:
                student_logits = student_logits.squeeze(1)
                s_l = student_logits
            else:
                s_l = student_logits

            if teacher_logits.dim() == 4:
                teacher_logits = teacher_logits.squeeze(1)
                t_l = teacher_logits
            else:
                t_l = teacher_logits

        s_l = s_l[mask]
        t_l = t_l[mask].detach()

        soft_loss = F.mse_loss(s_l, t_l)

        return self.alpha * hard_loss + (1.0 - self.alpha) * soft_loss

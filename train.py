from data_utils import calculate_model_flops_thop, VOCSegmentationDataset
from torch.utils.data import DataLoader
from train_utils import (
    FocalDiceLoss,
    visualize_random_validation_samples,
    BinaryClassDiceScore,
)
import torch
import wandb


def train(model, config, device):
    model = model.to(device)
    torch.backends.cudnn.benchmark = True

    res = calculate_model_flops_thop(model)
    if res:
        mmacs, params, gflops = res
    else:
        mmacs, params, gflops = 0.0, 0, 0.0

    config_dict = config.to_dict()
    config_dict["mmacs"] = mmacs
    config_dict["params"] = params
    config_dict["gflops"] = gflops
    config_dict["model_name"] = model.__class__.__name__
    config_dict["model_params"] = model.state_dict()
    wandb.init(
        project=config.WANDB_PROJECT,
        name=config.WANDB_RUN_NAME,
        reinit=True,
        config=config_dict,
    )

    print(f"Using device: {device}")

    train_dataset = VOCSegmentationDataset(config.DATA_DIR, "train", config)
    val_dataset = VOCSegmentationDataset(config.DATA_DIR, "val", config)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    dice_score_metric = BinaryClassDiceScore(ignore_index=config.IGNORE_INDEX).to(
        device
    )

    class_weights = torch.ones(config.NUM_CLASSES).to(device)
    class_weights[0] = 0.1
    criterion = FocalDiceLoss(
        num_classes=config.NUM_CLASSES,
        weight=class_weights,
        ignore_index=config.IGNORE_INDEX,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scaler = torch.amp.GradScaler(device.type)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.LEARNING_RATE,
        steps_per_epoch=len(train_loader),
        epochs=config.EPOCHS,
        pct_start=0.3,
    )

    best_val_dice = 0.0
    patience = 10
    epochs_without_improvement = 0
    best_epoch = 0

    for epoch in range(config.EPOCHS):
        model.train()
        train_loss = 0.0

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast(device.type):
                outputs = model(images)
                loss = criterion(outputs, masks)

            # Backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0

        dice_score_metric.reset()
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)

                outputs = model(images)
                loss = criterion(outputs, masks)

                val_loss += loss.item()

                dice_score_metric.update(outputs, masks)

        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = dice_score_metric.compute().item()

        print(
            f"Epoch [{epoch + 1}/{config.EPOCHS}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Dice: {avg_val_dice:.4f}"
        )

        wandb.log(
            {
                "epoch": epoch + 1,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "val_dice": avg_val_dice,
            }
        )

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            checkpoint_path = f"models/weights/{model.__class__.__name__}.pth"
            torch.save(model.state_dict(), checkpoint_path)

            print(f"New best model saved with Dice Score: {best_val_dice:.4f}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered after {patience} epochs without improvement!"
            )
            print(
                f"Best Dice Score: {best_val_dice:.4f} achieved at epoch {best_epoch}"
            )
            break

    artifact = wandb.Artifact("model-weights", type="model")
    artifact.add_file(checkpoint_path)
    wandb.log_artifact(artifact)

    if hasattr(model, "switch_to_deploy"):
        model.switch_to_deploy()
    (_, _, gflops) = calculate_model_flops_thop(model)
    print(f"Deployable Model GFLOPS: {gflops}")
    print(f"Best Validation Dice: {best_val_dice}")
    print(f"Dice / GFLOPS: {best_val_dice / gflops}")
    wandb.log(
        {
            "deployable_gflops": gflops,
            "best_val_dice": best_val_dice,
            "dice_per_gflops": best_val_dice / gflops,
        }
    )

    visualize_random_validation_samples(model, val_dataset, config, device)

    wandb.finish()
    print("Training Complete!")

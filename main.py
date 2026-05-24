import torch

from models import ExtremeNanoSegV2 as Model
from train import train


class Config:
    DATA_DIR: str = "./VOC2012_train_val"

    IMG_SIZE: int = 300
    NUM_CLASSES: int = 21
    IGNORE_INDEX: int = 255
    BATCH_SIZE: int = 32
    EPOCHS: int = 200
    LEARNING_RATE: float = 4e-4
    WEIGHT_DECAY: float = 1e-2

    WANDB_PROJECT: str = "pascal-voc-efficient-seg"
    WANDB_RUN_NAME: str = f"{Model.__name__}_f1"

    @staticmethod
    def to_dict() -> dict:
        return {
            "img_size": Config.IMG_SIZE,
            "num_classes": Config.NUM_CLASSES,
            "ignore_index": Config.IGNORE_INDEX,
            "batch_size": Config.BATCH_SIZE,
            "epochs": Config.EPOCHS,
            "learning_rate": Config.LEARNING_RATE,
            "weight_decay": Config.WEIGHT_DECAY,
            "device": device.type,
        }


if __name__ == "__main__":
    torch.manual_seed(45)
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Model(num_classes=Config.NUM_CLASSES)
    train(model, config, device)

import os
import torch

from models import AsymmetricSqueezeModel as StudentModel
from models.DeepLabTeacher import DeepLabTeacher as TeacherModel
from train_kd import train_kd
from train import train as train_teacher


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
    WANDB_RUN_NAME: str = f"{StudentModel.__name__}_KD_f"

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
            "teacher": TeacherModel.__name__,
        }


if __name__ == "__main__":
    torch.manual_seed(45)
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    student = StudentModel(num_classes=Config.NUM_CLASSES)
    teacher = TeacherModel(num_classes=Config.NUM_CLASSES, pretrained=True)

    teacher_weights_path = f"models/weights/{TeacherModel.__name__}.pth"
    if not os.path.exists(teacher_weights_path):
        print(
            f"Teacher weights not found at {teacher_weights_path}. Starting Fine-tuning..."
        )
        original_lr = config.LEARNING_RATE
        config.LEARNING_RATE = 1e-4
        config.WANDB_RUN_NAME = f"{TeacherModel.__name__}_FineTune_f"

        train_teacher(teacher, config, device)
        config.LEARNING_RATE = original_lr
    else:
        print(f"Teacher weights found at {teacher_weights_path}. Skipping Fine-tuning.")

    teacher.load_state_dict(
        torch.load(teacher_weights_path, map_location=device, weights_only=True)
    )
    teacher.eval()

    config.WANDB_RUN_NAME = f"{StudentModel.__name__}_KD_f"
    train_kd(student, teacher, config, device)

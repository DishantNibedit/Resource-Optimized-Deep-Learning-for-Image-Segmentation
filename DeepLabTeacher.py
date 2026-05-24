import torch.nn as nn
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights,
)


class DeepLabTeacher(nn.Module):
    def __init__(self, num_classes=21, pretrained=True):
        super().__init__()
        if pretrained:
            self.model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        else:
            self.model = deeplabv3_resnet50(weights=None)

        self.model.classifier[4] = nn.Conv2d(
            256, num_classes, kernel_size=(1, 1), stride=(1, 1)
        )
        if self.model.aux_classifier is not None:
            self.model.aux_classifier[4] = nn.Conv2d(
                256, num_classes, kernel_size=(1, 1), stride=(1, 1)
            )

    def forward(self, x):
        return self.model(x)["out"]

    def switch_to_deploy(self):
        pass

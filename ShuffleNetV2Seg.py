import torch.nn as nn
import torch.nn.functional as F


class ShuffleNetV2Seg(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(16, 24, 3, 2, 1, groups=4, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(24, 32, 3, 2, 1, groups=8, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage4 = nn.Sequential(
            nn.Conv2d(32, 40, 3, 2, 1, groups=8, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            nn.Conv2d(40, 40, 1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(40, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 24, 3, 1, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        _, _, h, w = x.shape

        x = self.conv1(x)
        x2 = self.stage2(x)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)

        x = self.decoder(x4)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.classifier(x)

        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return x

    def switch_to_deploy(self):
        pass

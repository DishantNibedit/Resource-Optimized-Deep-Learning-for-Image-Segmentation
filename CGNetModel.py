import torch.nn as nn
import torch.nn.functional as F


class CGNetModel(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(3),
            nn.PReLU(),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.PReLU(),
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(4, 4, kernel_size=3, padding=2, dilation=2, groups=4, bias=False),
            nn.BatchNorm2d(4),
            nn.PReLU(),
        )

        self.head = nn.Conv2d(4, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        pass

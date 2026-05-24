import torch.nn as nn
import torch.nn.functional as F


class LightweightUNet(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        # Simplified encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 6, 3, 2, 1, bias=False),
            nn.BatchNorm2d(6),
            nn.ReLU(inplace=True),
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(6, 10, 3, 2, 1, bias=False),
            nn.BatchNorm2d(10),
            nn.ReLU(inplace=True),
        )

        self.enc3 = nn.Sequential(
            nn.Conv2d(10, 14, 3, 2, 1, bias=False),
            nn.BatchNorm2d(14),
            nn.ReLU(inplace=True),
        )

        # Bridge
        self.bridge = nn.Sequential(
            nn.Conv2d(14, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        # Simplified decoder
        self.dec3 = nn.Sequential(
            nn.Conv2d(16, 14, 3, 1, 1, bias=False),
            nn.BatchNorm2d(14),
            nn.ReLU(inplace=True),
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(14, 10, 3, 1, 1, bias=False),
            nn.BatchNorm2d(10),
            nn.ReLU(inplace=True),
        )

        self.dec1 = nn.Sequential(
            nn.Conv2d(10, 6, 3, 1, 1, bias=False),
            nn.BatchNorm2d(6),
            nn.ReLU(inplace=True),
        )

        # Output
        self.outc = nn.Conv2d(6, num_classes, 1)

    def forward(self, x):
        _, _, h, w = x.shape

        # Encoder
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)

        # Bridge
        x = self.bridge(x3)

        # Decoder with upsampling
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.dec1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        # Output
        x = self.outc(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

        return x

    def switch_to_deploy(self):
        pass

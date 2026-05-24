import torch.nn as nn
import torch.nn.functional as F


class UltraLightConv(nn.Module):
    """Ultra-lightweight depthwise separable convolution"""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.Hardswish(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class FastSCNNModelV2(nn.Module):
    """Ultra-lightweight FastSCNN with minimal GFLOPs"""

    def __init__(self, num_classes=21):
        super().__init__()

        # Ultra-aggressive downsampling stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=4, padding=1, bias=False),  # 300->75
            nn.BatchNorm2d(8),
            nn.Hardswish(inplace=True),
        )

        # Minimal bottleneck
        self.bottleneck = nn.Sequential(
            UltraLightConv(8, 12, stride=2),  # 75->37
            UltraLightConv(12, 16, stride=1),  # 37->37
        )

        # Lightweight classifier
        self.classifier = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.bottleneck(x)
        x = self.classifier(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return x

    def switch_to_deploy(self):
        pass

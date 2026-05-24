import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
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


class AsymmetricSqueezeModelV2(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(6),
            nn.Hardswish(inplace=True),
        )

        self.body = nn.Sequential(
            DepthwiseSeparableConv(6, 10, stride=2),
            DepthwiseSeparableConv(10, 14, stride=1),
        )

        self.head = nn.Conv2d(14, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.body(x)
        x = self.head(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return x

    def switch_to_deploy(self):
        pass


class AsymmetricSqueezeModel(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.Hardswish(inplace=True),
        )

        self.body = nn.Sequential(
            DepthwiseSeparableConv(12, 16, stride=2),
            DepthwiseSeparableConv(16, 24, stride=2),
            DepthwiseSeparableConv(24, 32, stride=1),
            DepthwiseSeparableConv(32, 48, stride=1),
        )

        self.head = nn.Conv2d(48, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.body(x)
        x = self.head(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return x

    def switch_to_deploy(self):
        pass

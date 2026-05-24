import torch.nn as nn
import torch.nn.functional as F
import math


class ECABlock(nn.Module):
    def __init__(self, channels, b=1, gamma=2):
        super().__init__()
        kernel_size = int(abs((math.log(channels, 2) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        v = self.avg_pool(x)
        v = v.squeeze(-1).squeeze(-1).unsqueeze(1)
        v = self.conv(v)
        v = v.squeeze(1).unsqueeze(-1).unsqueeze(-1)
        return x * self.sigmoid(v)


class UltraLightConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.stride = stride

        # groups = max(1, in_ch // 4)
        groups = 1
        target_groups = max(1, in_ch // 4)
        for g in range(target_groups, 0, -1):
            if in_ch % g == 0 and out_ch % g == 0:
                groups = g
                break

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )

        if stride == 1 and in_ch == out_ch:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(
                in_ch, out_ch, kernel_size=1, stride=stride, bias=False
            )
            self.skip_bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        out = self.conv(x)
        if hasattr(self, "skip"):
            out = out + self.skip_bn(self.skip(x))
        return out


class NanoSeg(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, stride=16, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.Hardswish(inplace=True),
        )

        self.bottleneck = nn.Sequential(
            UltraLightConv(4, 8, stride=2),
            UltraLightConv(8, 12, stride=1),
            ECABlock(12),
        )

        self.head = nn.Conv2d(12, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.bottleneck(x)
        x = self.head(x)

        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        """Minimal deploy mode for consistency"""
        pass


class MicroSeg(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, stride=12, padding=1, bias=False),
            nn.BatchNorm2d(6),
            nn.Hardswish(inplace=True),
        )

        self.stage1 = nn.Sequential(
            UltraLightConv(6, 10, stride=2),
            UltraLightConv(10, 14, stride=1),
        )

        self.stage2 = nn.Sequential(
            UltraLightConv(14, 18, stride=2),
            ECABlock(18),
        )

        self.head = nn.Conv2d(18, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.head(x)

        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        """Minimal deploy mode for consistency"""
        pass


class ExtremeNanoSeg(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=20, padding=1, bias=False),
            nn.BatchNorm2d(3),
            nn.Hardswish(inplace=True),
        )

        self.block = nn.Sequential(
            UltraLightConv(3, 6, stride=1),
            UltraLightConv(6, 9, stride=1),
        )

        self.head = nn.Conv2d(9, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.block(x)
        x = self.head(x)

        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        """Minimal deploy mode for consistency"""
        pass

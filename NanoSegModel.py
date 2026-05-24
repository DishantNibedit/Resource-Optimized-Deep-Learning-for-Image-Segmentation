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

        groups = max(1, in_ch // 4)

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


class NanoSegModel(nn.Module):
    def __init__(self, num_classes=21, scale="nano"):
        super().__init__()

        scale_configs = {
            "nano": {
                "stem_stride": 20,
                "stem_out": 3,
                "bottleneck_in": 3,
                "bottleneck_mid": 6,
                "bottleneck_out": 8,
                "head_in": 8,
            },
            "micro": {
                "stem_stride": 25,
                "stem_out": 4,
                "bottleneck_in": 4,
                "bottleneck_mid": 8,
                "bottleneck_out": 8,
                "head_in": 8,
            },
            "extreme": {
                "stem_stride": 30,
                "stem_out": 2,
                "bottleneck_in": 2,
                "bottleneck_mid": 4,
                "bottleneck_out": 4,
                "head_in": 4,
            },
            "atomic": {
                "stem_stride": 37,
                "stem_out": 2,
                "bottleneck_in": 2,
                "bottleneck_mid": 3,
                "bottleneck_out": 3,
                "head_in": 3,
            },
        }

        if scale not in scale_configs:
            raise ValueError(f"Scale must be one of {list(scale_configs.keys())}")

        cfg = scale_configs[scale]

        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                cfg["stem_out"],
                kernel_size=3,
                stride=cfg["stem_stride"],
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(cfg["stem_out"]),
            nn.Hardswish(inplace=True),
        )

        if scale == "atomic":
            self.block = nn.Sequential(
                nn.Conv2d(
                    cfg["stem_out"], cfg["bottleneck_mid"], kernel_size=1, bias=False
                ),
                nn.BatchNorm2d(cfg["bottleneck_mid"]),
                nn.Hardswish(inplace=True),
            )
        else:
            self.bottleneck = nn.Sequential(
                nn.Conv2d(
                    cfg["stem_out"],
                    cfg["bottleneck_mid"],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    groups=cfg["stem_out"],
                    bias=False,
                ),
                nn.BatchNorm2d(cfg["bottleneck_mid"]),
                nn.Hardswish(inplace=True),
                nn.Conv2d(
                    cfg["bottleneck_mid"],
                    cfg["bottleneck_out"],
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm2d(cfg["bottleneck_out"]),
                nn.Hardswish(inplace=True),
            )

            if scale == "nano":
                self.bottleneck.add_module("eca", ECABlock(cfg["bottleneck_out"]))

        self.head = nn.Conv2d(cfg["head_in"], num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)

        if hasattr(self, "block"):
            x = self.block(x)
        else:
            x = self.bottleneck(x)

        x = self.head(x)

        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        pass


# Backward compatibility aliases
def NanoSegV2(num_classes=21):
    return NanoSegModel(num_classes, scale="nano")


def MicroSegV2(num_classes=21):
    return NanoSegModel(num_classes, scale="micro")


def ExtremeNanoSegV2(num_classes=21):
    return NanoSegModel(num_classes, scale="extreme")


def AtomicSeg(num_classes=21):
    return NanoSegModel(num_classes, scale="atomic")

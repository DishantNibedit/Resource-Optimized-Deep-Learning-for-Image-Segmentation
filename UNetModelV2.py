import torch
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


class RepDepthwiseConv(nn.Module):
    def __init__(self, in_ch, stride=1, dilation=1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.in_ch = in_ch
        self.stride = stride
        self.dilation = dilation
        padding = dilation

        if deploy:
            self.reparam_conv = nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_ch,
                bias=True,
            )
        else:
            self.conv3x3 = nn.Sequential(
                nn.Conv2d(
                    in_ch,
                    in_ch,
                    kernel_size=3,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=in_ch,
                    bias=False,
                ),
                nn.BatchNorm2d(in_ch),
            )
            self.conv1x1 = nn.Sequential(
                nn.Conv2d(
                    in_ch,
                    in_ch,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    groups=in_ch,
                    bias=False,
                ),
                nn.BatchNorm2d(in_ch),
            )
            if stride == 1:
                self.identity = nn.BatchNorm2d(in_ch)
            else:
                self.identity = None

    def forward(self, x):
        if self.deploy:
            return self.reparam_conv(x)

        out = self.conv3x3(x) + self.conv1x1(x)
        if self.identity is not None:
            out += self.identity(x)
        return out

    def switch_to_deploy(self):
        if self.deploy:
            return
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv3x3[0], self.conv3x3[1])
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv1x1[0], self.conv1x1[1])

        padded_1x1 = F.pad(kernel1x1, [1, 1, 1, 1])

        kernel = kernel3x3 + padded_1x1
        bias = bias3x3 + bias1x1

        if self.identity is not None:
            id_kernel, id_bias = self._get_id_tensor(self.in_ch)
            kernel += id_kernel
            bias += id_bias

        self.reparam_conv = nn.Conv2d(
            self.in_ch,
            self.in_ch,
            kernel_size=3,
            stride=self.stride,
            padding=self.dilation,
            dilation=self.dilation,
            groups=self.in_ch,
            bias=True,
        )
        self.reparam_conv.weight.data = kernel
        self.reparam_conv.bias.data = bias

        for name in ["conv3x3", "conv1x1", "identity"]:
            if hasattr(self, name):
                delattr(self, name)
        self.deploy = True

    def _fuse_bn_tensor(self, conv, bn):
        kernel = conv.weight
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def _get_id_tensor(self, channels):
        kernel = torch.zeros((channels, 1, 3, 3), device=self.conv3x3[0].weight.device)
        kernel[:, 0, 1, 1] = 1.0
        bn = self.identity
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        self.depthwise = RepDepthwiseConv(in_ch, stride=stride, dilation=dilation)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_ch)
        self.eca = ECABlock(out_ch)
        self.act = nn.Hardswish(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.act(x)
        x = self.pointwise(x)
        x = self.bn_pw(x)
        x = self.eca(x)
        return self.act(x)


class UNetModelV2(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        cfg = {
            "inc": 8,
            "down1": 16,
            "down2": 24,
            "down3": 32,
            "down4": 48,
            "dec4": 32,
            "dec3": 24,
            "dec2": 16,
            "dec1": 8,
        }

        self.inc = nn.Sequential(
            nn.Conv2d(3, cfg["inc"], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(cfg["inc"]),
            nn.Hardswish(inplace=True),
        )
        self.down1 = nn.Sequential(
            DepthwiseSeparableConv(cfg["inc"], cfg["down1"], stride=2),
            DepthwiseSeparableConv(cfg["down1"], cfg["down1"], stride=1),
        )
        self.down2 = nn.Sequential(
            DepthwiseSeparableConv(cfg["down1"], cfg["down2"], stride=2),
            DepthwiseSeparableConv(cfg["down2"], cfg["down2"], stride=1),
        )
        self.down3 = nn.Sequential(
            DepthwiseSeparableConv(cfg["down2"], cfg["down3"], stride=2),
            DepthwiseSeparableConv(cfg["down3"], cfg["down3"], stride=1),
        )
        self.down4 = nn.Sequential(
            DepthwiseSeparableConv(cfg["down3"], cfg["down4"], stride=2),
            DepthwiseSeparableConv(cfg["down4"], cfg["down4"], stride=1, dilation=2),
        )

        self.dec4 = DepthwiseSeparableConv(cfg["down4"] + cfg["down3"], cfg["dec4"])
        self.dec3 = DepthwiseSeparableConv(cfg["dec4"] + cfg["down2"], cfg["dec3"])
        self.dec2 = DepthwiseSeparableConv(cfg["dec3"] + cfg["down1"], cfg["dec2"])
        self.dec1 = DepthwiseSeparableConv(cfg["dec2"] + cfg["inc"], cfg["dec1"])
        self.outc = nn.Conv2d(cfg["dec1"], num_classes, kernel_size=1)

    def forward(self, x):
        _, _, h, w = x.shape
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = F.interpolate(x5, size=x4.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x4], dim=1)
        x = self.dec4(x)

        x = F.interpolate(x, size=x3.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x3], dim=1)
        x = self.dec3(x)

        x = F.interpolate(x, size=x2.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x2], dim=1)
        x = self.dec2(x)

        x = F.interpolate(x, size=x1.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x1], dim=1)
        x = self.dec1(x)

        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        x = self.outc(x)
        return x

    def switch_to_deploy(self):
        for m in self.modules():
            if hasattr(m, "switch_to_deploy") and m != self:
                m.switch_to_deploy()


# Backward compatibility alias
def MicroUNetModelV2(num_classes=21):
    return UNetModelV2(num_classes)

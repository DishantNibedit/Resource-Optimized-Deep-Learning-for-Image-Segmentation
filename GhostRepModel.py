import torch
import torch.nn as nn
import torch.nn.functional as F


class RepDepthwiseConv(nn.Module):
    def __init__(self, in_ch, stride=1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.in_ch = in_ch
        self.stride = stride
        padding = 1

        if deploy:
            self.reparam_conv = nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=padding,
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
            self.in_ch, self.in_ch, 3, self.stride, 1, groups=self.in_ch, bias=True
        )
        self.reparam_conv.weight.data = kernel
        self.reparam_conv.bias.data = bias

        for name in ["conv3x3", "conv1x1", "identity"]:
            if hasattr(self, name):
                delattr(self, name)
        self.deploy = True

    def _fuse_bn_tensor(self, conv, bn):
        k, rm, rv, gamma, beta, eps = (
            conv.weight,
            bn.running_mean,
            bn.running_var,
            bn.weight,
            bn.bias,
            bn.eps,
        )
        std = (rv + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return k * t, beta - rm * gamma / std

    def _get_id_tensor(self, channels):
        k = torch.zeros((channels, 1, 3, 3), device=self.conv3x3[0].weight.device)
        k[:, 0, 1, 1] = 1.0
        rm, rv, gamma, beta, eps = (
            self.identity.running_mean,
            self.identity.running_var,
            self.identity.weight,
            self.identity.bias,
            self.identity.eps,
        )
        std = (rv + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return k * t, beta - rm * gamma / std


class GhostModule(nn.Module):
    def __init__(self, in_ch, out_ch, ratio=2, stride=1):
        super().__init__()
        self.out_ch = out_ch
        init_channels = out_ch // ratio
        new_channels = out_ch - init_channels

        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_ch, init_channels, 1, stride, 0, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True),
        )

        self.cheap_operation = RepDepthwiseConv(init_channels, stride=1)

        if init_channels != new_channels:
            self.cheap_pw = nn.Sequential(
                nn.Conv2d(init_channels, new_channels, 1, bias=False),
                nn.BatchNorm2d(new_channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.cheap_pw = nn.Sequential(
                nn.BatchNorm2d(new_channels), nn.ReLU(inplace=True)
            )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        x2 = self.cheap_pw(x2)
        out = torch.cat([x1, x2], dim=1)
        return out


class GhostBottleneck(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch, stride=1):
        super().__init__()
        self.stride = stride

        self.ghost1 = GhostModule(in_ch, hid_ch, ratio=2, stride=1)

        if stride == 2:
            self.shortcut_dw = RepDepthwiseConv(in_ch, stride=stride)
            self.shortcut_pw = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False), nn.BatchNorm2d(out_ch)
            )
            self.dw = RepDepthwiseConv(hid_ch, stride=stride)
        else:
            self.dw = nn.Identity()
            if in_ch == out_ch:
                self.shortcut_dw = nn.Identity()
                self.shortcut_pw = nn.Identity()
            else:
                self.shortcut_dw = nn.Identity()
                self.shortcut_pw = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(out_ch),
                )

        self.ghost2 = GhostModule(hid_ch, out_ch, ratio=2, stride=1)

    def forward(self, x):
        res = self.shortcut_pw(self.shortcut_dw(x))

        x = self.ghost1(x)
        x = self.dw(x)
        x = self.ghost2(x)

        return x + res


class GhostRepModel(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.inc = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.down1 = GhostBottleneck(16, 32, 24, stride=2)
        self.down2 = GhostBottleneck(24, 48, 32, stride=2)
        self.down3 = GhostBottleneck(32, 64, 48, stride=2)
        self.down4 = GhostBottleneck(48, 96, 64, stride=2)

        self.up4 = nn.Conv2d(64 + 48, 48, 1, bias=False)
        self.dec4 = GhostModule(48, 48)

        self.up3 = nn.Conv2d(48 + 32, 32, 1, bias=False)
        self.dec3 = GhostModule(32, 32)

        self.up2 = nn.Conv2d(32 + 24, 24, 1, bias=False)
        self.dec2 = GhostModule(24, 24)

        self.up1 = nn.Conv2d(24 + 16, 16, 1, bias=False)
        self.dec1 = GhostModule(16, 16)

        self.outc = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = F.interpolate(x5, size=x4.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x4], dim=1)
        x = self.up4(x)
        x = self.dec4(x)

        x = F.interpolate(x, size=x3.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x3], dim=1)
        x = self.up3(x)
        x = self.dec3(x)

        x = F.interpolate(x, size=x2.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x2], dim=1)
        x = self.up2(x)
        x = self.dec2(x)

        x = F.interpolate(x, size=x1.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x1], dim=1)
        x = self.up1(x)
        x = self.dec1(x)

        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        x = self.outc(x)
        return x

    def switch_to_deploy(self):
        for m in self.modules():
            if hasattr(m, "switch_to_deploy") and m != self:
                m.switch_to_deploy()

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid_channels = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid_channels, kernel_size=1)
        self.act = nn.Hardswish(inplace=True)
        self.fc2 = nn.Conv2d(mid_channels, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        w = self.avg_pool(x)
        w = self.fc1(w)
        w = self.act(w)
        w = self.fc2(w)
        w = self.sigmoid(w)
        return x * w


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


class InvertedResidualRep(nn.Module):
    def __init__(self, inp, hidden_dim, oup, stride, use_se, use_hs):
        super().__init__()
        self.identity = stride == 1 and inp == oup

        if inp == hidden_dim:
            self.conv = nn.Sequential(
                RepDepthwiseConv(hidden_dim, stride=stride),
                nn.Hardswish(inplace=True) if use_hs else nn.ReLU(inplace=True),
                SEBlock(hidden_dim) if use_se else nn.Identity(),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.Hardswish(inplace=True) if use_hs else nn.ReLU(inplace=True),
                RepDepthwiseConv(hidden_dim, stride=stride),
                nn.Hardswish(inplace=True) if use_hs else nn.ReLU(inplace=True),
                SEBlock(hidden_dim) if use_se else nn.Identity(),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.identity:
            return x + self.conv(x)
        else:
            return self.conv(x)


class LRASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.aspp1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True),
        )
        self.aspp2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out1 = self.aspp1(x)
        out2 = self.aspp2(x)
        return out1 * F.interpolate(
            out2, size=x.shape[2:], mode="bilinear", align_corners=False
        )


class MobileNetV3LRASPPModel(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.Hardswish(inplace=True),
        )

        bneck_cfgs = [
            [8, 8, 8, 2, True, False],
            [8, 16, 16, 2, True, False],
            [16, 32, 16, 1, True, True],
            [16, 32, 24, 2, True, True],
            [24, 48, 24, 1, True, True],
        ]

        self.features = nn.ModuleList()
        for cfg in bneck_cfgs:
            self.features.append(InvertedResidualRep(*cfg))

        self.lraspp = LRASPP(24, 16)

        self.low_level_conv = nn.Sequential(
            nn.Conv2d(8, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.Hardswish(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(16 + 8, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
            nn.Conv2d(16, num_classes, 1),
        )

    def forward(self, x):
        _, _, h, w = x.shape
        x = self.stem(x)
        low_level_features = self.features[0](x)  # OS=4

        x = low_level_features
        for i in range(1, len(self.features)):
            x = self.features[i](x)

        x = self.lraspp(x)
        x = F.interpolate(
            x, size=low_level_features.shape[2:], mode="bilinear", align_corners=False
        )

        low_level_features = self.low_level_conv(low_level_features)
        x = torch.cat([x, low_level_features], dim=1)

        x = self.fuse(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return x

    def switch_to_deploy(self):
        for m in self.modules():
            if hasattr(m, "switch_to_deploy") and m != self:
                m.switch_to_deploy()

import torch
import torch.nn as nn
import torch.nn.functional as F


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
            3,
            self.stride,
            self.dilation,
            self.dilation,
            self.in_ch,
            bias=True,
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


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        self.depthwise = RepDepthwiseConv(in_ch, stride=stride, dilation=dilation)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.act(x)
        x = self.pointwise(x)
        x = self.bn_pw(x)
        return self.act(x)


class RepBottleneck(nn.Module):
    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        hid_ch = in_ch * expand_ratio
        self.use_res_connect = stride == 1 and in_ch == out_ch

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, hid_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hid_ch),
            nn.ReLU(inplace=True),
            RepDepthwiseConv(hid_ch, stride),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class PPM(nn.Module):
    def __init__(self, in_dim, reduction_dim, bins=(1, 2, 3, 6)):
        super().__init__()
        self.features = nn.ModuleList()
        for bin_scale in bins:
            self.features.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(bin_scale),
                    nn.Conv2d(in_dim, reduction_dim, 1, bias=False),
                    nn.BatchNorm2d(reduction_dim),
                    nn.ReLU(inplace=True),
                )
            )

    def forward(self, x):
        h, w = x.shape[2:]
        out = [x]
        for f in self.features:
            pool_out = f(x)
            out.append(
                F.interpolate(pool_out, (h, w), mode="bilinear", align_corners=False)
            )
        return torch.cat(out, 1)


class FeatureFusionModule(nn.Module):
    def __init__(self, higher_in_ch, lower_in_ch, out_ch):
        super().__init__()
        self.higher_conv = nn.Sequential(
            nn.Conv2d(higher_in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)
        )
        self.lower_conv = nn.Sequential(
            nn.Conv2d(lower_in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)
        )
        self.dwconv = RepDepthwiseConv(out_ch, stride=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, higher_res, lower_res):
        lower_res = F.interpolate(
            lower_res, size=higher_res.shape[2:], mode="bilinear", align_corners=False
        )
        higher_features = self.higher_conv(higher_res)
        lower_features = self.lower_conv(lower_res)
        out = higher_features + lower_features
        out = self.act(out)
        out = self.dwconv(out)
        out = self.bn(out)
        return self.act(out)


class FastSCNNModel(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        self.learning_to_downsample = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(16, 24, stride=2),
            DepthwiseSeparableConv(24, 32, stride=2),
        )

        self.global_feature_extractor = nn.Sequential(
            RepBottleneck(32, 48, 2, 3),
            RepBottleneck(48, 48, 1, 3),
            RepBottleneck(48, 64, 2, 3),
            RepBottleneck(64, 64, 1, 3),
        )

        self.ppm = PPM(64, 16, bins=(1, 2, 3, 6))
        self.gf_conv = nn.Sequential(
            nn.Conv2d(64 + 16 * 4, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.feature_fusion = FeatureFusionModule(
            higher_in_ch=32, lower_in_ch=64, out_ch=64
        )

        self.classifier = nn.Sequential(
            DepthwiseSeparableConv(64, 64, stride=1),
            DepthwiseSeparableConv(64, 64, stride=1),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self, x):
        _, _, h, w = x.shape

        higher_res = self.learning_to_downsample(x)

        lower_res = self.global_feature_extractor(higher_res)
        lower_res = self.ppm(lower_res)
        lower_res = self.gf_conv(lower_res)

        fused = self.feature_fusion(higher_res, lower_res)

        out = self.classifier(fused)

        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return out

    def switch_to_deploy(self):
        for m in self.modules():
            if hasattr(m, "switch_to_deploy") and m != self:
                m.switch_to_deploy()

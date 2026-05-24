import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = ConvBNReLU(in_ch, in_ch, 3, stride, 1, groups=in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn_p = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn_p(self.pointwise(self.depthwise(x))))


class ContextBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        hid_ch = in_ch * expand_ratio
        self.use_res = stride == 1 and in_ch == out_ch

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, hid_ch, 1, bias=False),
            nn.BatchNorm2d(hid_ch),
            nn.ReLU(inplace=True),
            ConvBNReLU(hid_ch, hid_ch, 3, stride, 1, groups=hid_ch),
            nn.Conv2d(hid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        if self.use_res:
            return x + self.conv(x)
        return self.conv(x)


class BilateralGuidedAggregationLayer(nn.Module):
    def __init__(self, sp_ch, cp_ch, out_ch):
        super().__init__()
        self.sp_dw = ConvBNReLU(sp_ch, sp_ch, 3, 2, 1, groups=sp_ch)
        self.sp_conv = nn.Sequential(
            nn.Conv2d(sp_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)
        )

        self.cp_up = nn.Sequential(
            nn.Conv2d(cp_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)
        )

        self.sp_dw_c = ConvBNReLU(sp_ch, out_ch, 3, 2, 1)

        self.fusion = ConvBNReLU(out_ch, out_ch, 3, 1, 1)
        self.sp_sig = nn.Sigmoid()
        self.cp_sig = nn.Sigmoid()

    def forward(self, sp_feat, cp_feat):
        cp_up = self.cp_up(cp_feat)
        cp_up = F.interpolate(
            cp_up, size=sp_feat.shape[2:], mode="bilinear", align_corners=False
        )

        sp_conv = self.sp_conv(sp_feat)

        sp_out = sp_conv * self.cp_sig(cp_up)

        sp_dw_c = self.sp_dw_c(sp_feat)
        if sp_dw_c.shape[2:] != cp_feat.shape[2:]:
            sp_dw_c = F.interpolate(
                sp_dw_c, size=cp_feat.shape[2:], mode="bilinear", align_corners=False
            )

        cp_out = cp_feat * self.sp_sig(sp_dw_c)
        if cp_out.shape[2:] != sp_feat.shape[2:]:
            cp_out = F.interpolate(
                cp_out, size=sp_feat.shape[2:], mode="bilinear", align_corners=False
            )

        out = self.fusion(sp_out + cp_out)
        return out


class BiSeNetModel(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()

        # Spatial Path - reduced channels
        self.spatial_path = nn.Sequential(
            ConvBNReLU(3, 4, 3, 2, 1),  # 1/2
            ConvBNReLU(4, 8, 3, 2, 1),  # 1/4
            ConvBNReLU(8, 12, 3, 2, 1),  # 1/8
        )

        # Context Path - reduced channels
        self.stem = nn.Sequential(
            ConvBNReLU(3, 4, 3, 2, 1),
            DepthwiseSeparableConv(4, 8, stride=2),  # 1/4
        )

        self.context3 = nn.Sequential(
            ContextBlock(8, 12, 2, 2), ContextBlock(12, 12, 1, 2)
        )
        self.context4 = nn.Sequential(
            ContextBlock(12, 16, 2, 2), ContextBlock(16, 16, 1, 2)
        )
        self.context5 = nn.Sequential(
            ContextBlock(16, 20, 2, 2), ContextBlock(20, 20, 1, 2)
        )

        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), ConvBNReLU(20, 20, 1, 1, 0)
        )

        self.bga = BilateralGuidedAggregationLayer(12, 20, 20)

        self.seg_head = nn.Sequential(
            ConvBNReLU(20, 20, 3, 1, 1), nn.Conv2d(20, num_classes, 1)
        )

    def forward(self, x):
        _, _, h, w = x.shape

        # Spatial
        sp_feat = self.spatial_path(x)  # OS=8

        # Context
        cx = self.stem(x)
        cx = self.context3(cx)
        cx = self.context4(cx)
        cx = self.context5(cx)

        tail = self.global_context(cx)
        cp_feat = cx + tail

        fusion = self.bga(sp_feat, cp_feat)

        out = self.seg_head(fusion)
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return out

    def switch_to_deploy(self):
        pass

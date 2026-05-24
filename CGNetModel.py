import torch
import torch.nn as nn
import torch.nn.functional as F


class CGBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation=1, reduction=4):
        super().__init__()
        mid_ch = out_ch // 2

        self.conv_local = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, groups=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.PReLU(),
        )

        self.conv_context = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                groups=in_ch,
                bias=False,
            ),
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.PReLU(),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.global_context = nn.Sequential(
            nn.Linear(mid_ch * 2, (mid_ch * 2) // reduction),
            nn.ReLU(inplace=True),
            nn.Linear((mid_ch * 2) // reduction, mid_ch * 2),
            nn.Sigmoid(),
        )

        self.bn = nn.BatchNorm2d(out_ch)
        self.prelu = nn.PReLU()

    def forward(self, x):
        local_feat = self.conv_local(x)
        context_feat = self.conv_context(x)

        joint = torch.cat([local_feat, context_feat], dim=1)

        b, c, _, _ = joint.size()
        w = self.gap(joint).view(b, c)
        w = self.global_context(w).view(b, c, 1, 1)

        out = joint * w
        out = self.bn(out)

        if x.shape[1] == out.shape[1]:
            out = out + x

        return self.prelu(out)


class CGNetModel(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.PReLU(),
        )

        self.stage2 = nn.Sequential(
            CGBlock(8, 12),
            CGBlock(12, 12),
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.PReLU(),
            CGBlock(16, 16, dilation=2),
            CGBlock(16, 24, dilation=4),
        )

        self.head = nn.Conv2d(24, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        pass

import torch.nn as nn
import torch.nn.functional as F


class UltraMobileBlock(nn.Module):
    """Ultra-lightweight MobileOne block"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        
        # Minimal depthwise separable conv
        self.dw_conv = nn.Sequential(
            nn.Conv2d(
                in_ch, in_ch, kernel_size=3, stride=stride, 
                padding=1, groups=in_ch, bias=False
            ),
            nn.BatchNorm2d(in_ch),
            nn.Hardswish(inplace=True),
        )
        
        # Pointwise projection
        self.pw_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )

    def forward(self, x):
        x = self.dw_conv(x)
        x = self.pw_conv(x)
        return x


class MobileOneSegV2(nn.Module):
    """Ultra-lightweight MobileOneSeg with minimal GFLOPs"""
    def __init__(self, num_classes=21):
        super().__init__()
        
        # Ultra-lightweight stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, stride=4, padding=1, bias=False),  # 300->75
            nn.BatchNorm2d(6),
            nn.Hardswish(inplace=True),
        )
        
        # Minimal body
        self.body = nn.Sequential(
            UltraMobileBlock(6, 10, stride=2),  # 75->37
            UltraMobileBlock(10, 14, stride=1), # 37->37
        )
        
        # Final classifier
        self.classifier = nn.Conv2d(14, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.body(x)
        x = self.classifier(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return x

    def switch_to_deploy(self):
        pass

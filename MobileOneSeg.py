import torch.nn as nn
import torch.nn.functional as F


class MobileOneBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride

        if deploy:
            self.reparam_dw = nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=True,
            )
            self.reparam_pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)
        else:
            self.dw_3x3 = nn.Sequential(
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
            )
            self.dw_1x1 = nn.Sequential(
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

            self.pw_1x1 = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.deploy:
            x = self.act(self.reparam_dw(x))
            return self.act(self.reparam_pw(x))

        dw_out = self.dw_3x3(x) + self.dw_1x1(x)
        dw_out = self.act(dw_out)

        pw_out = self.pw_1x1(dw_out)
        return self.act(pw_out)

    def switch_to_deploy(self):
        if self.deploy:
            return

        dw_k3, dw_b3 = self._fuse_bn_tensor(self.dw_3x3[0], self.dw_3x3[1])
        dw_k1, dw_b1 = self._fuse_bn_tensor(self.dw_1x1[0], self.dw_1x1[1])
        dw_k1_padded = F.pad(dw_k1, [1, 1, 1, 1])

        dw_kernel = dw_k3 + dw_k1_padded
        dw_bias = dw_b3 + dw_b1

        pw_kernel, pw_bias = self._fuse_bn_tensor(self.pw_1x1[0], self.pw_1x1[1])

        self.reparam_dw = nn.Conv2d(
            self.in_ch,
            self.in_ch,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.in_ch,
            bias=True,
        )
        self.reparam_dw.weight.data = dw_kernel
        self.reparam_dw.bias.data = dw_bias

        self.reparam_pw = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, bias=True)
        self.reparam_pw.weight.data = pw_kernel
        self.reparam_pw.bias.data = pw_bias

        for name in ["dw_3x3", "dw_1x1", "pw_1x1"]:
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


class MobileOneSeg(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )

        self.stage1 = nn.Sequential(
            MobileOneBlock(8, 12, stride=2),
            MobileOneBlock(12, 12, stride=1),
        )

        self.stage2 = nn.Sequential(
            MobileOneBlock(12, 16, stride=2),
            MobileOneBlock(16, 16, stride=1),
        )

        self.stage3 = nn.Sequential(
            MobileOneBlock(16, 24, stride=2),
            MobileOneBlock(24, 24, stride=1),
        )

        self.head = nn.Conv2d(24, num_classes, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        for m in self.modules():
            if hasattr(m, "switch_to_deploy") and m != self:
                m.switch_to_deploy()

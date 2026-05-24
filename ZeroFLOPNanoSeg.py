import torch.nn as nn
import torch


class PoolFormerBlock(nn.Module):
    def __init__(self, dim, expansion_ratio=2):
        super().__init__()
        hidden_dim = int(dim * expansion_ratio)

        self.spatial_mixing = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(dim),
        )

        self.channel_mix = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.Hardswish(inplace=True),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

        self.activation = nn.Hardswish(inplace=True)

    def forward(self, x):
        identity = x
        x = self.spatial_mixing(x)
        x = self.channel_mix(x)
        x = self.activation(x + identity)
        return x


class ReparameterizedConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_branches=4):
        super().__init__()
        self.num_branches = num_branches
        self.in_channels = in_channels
        self.out_channels = out_channels

        base_channels = out_channels // num_branches
        remainder = out_channels % num_branches

        self.branches = nn.ModuleList()
        for i in range(num_branches):
            branch_channels = base_channels + (1 if i < remainder else 0)
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        branch_channels,
                        kernel_size=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(branch_channels),
                    nn.Hardswish(inplace=True),
                )
            )

        self.deploy_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.deploy_bn = nn.BatchNorm2d(out_channels)

        self._initialize_deploy_weights()

    def _initialize_deploy_weights(self):
        nn.init.kaiming_normal_(
            self.deploy_conv.weight, mode="fan_out", nonlinearity="relu"
        )

    def forward(self, x):
        if self.training:
            branch_outputs = []
            for branch in self.branches:
                branch_outputs.append(branch(x))
            return torch.cat(branch_outputs, dim=1)
        else:
            return self.deploy_bn(self.deploy_conv(x))

    def switch_to_deploy(self):
        fused_kernel = torch.zeros_like(self.deploy_conv.weight)

        out_idx = 0
        for i, branch in enumerate(self.branches):
            conv_layer = branch[0]
            bn_layer = branch[1]

            weight = conv_layer.weight
            running_var = bn_layer.running_var
            gamma = bn_layer.weight
            eps = bn_layer.eps

            fused_weight = (
                weight
                * gamma.view(-1, 1, 1, 1)
                / (running_var + eps).sqrt().view(-1, 1, 1, 1)
            )

            base_channels = self.out_channels // self.num_branches
            remainder = self.out_channels % self.num_branches
            branch_channels = base_channels + (1 if i < remainder else 0)

            fused_kernel[out_idx : out_idx + branch_channels] = fused_weight

            out_idx += branch_channels

        self.deploy_conv.weight.data = fused_kernel

        self.branches = nn.ModuleList()


class ZeroFLOPNanoSegTiny(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.downscale_factor = 4
        self.num_classes = num_classes
        bottleneck_dim = 12
        num_blocks = 2
        self.stem = nn.PixelUnshuffle(self.downscale_factor)

        stem_out_channels = 3 * self.downscale_factor * self.downscale_factor
        self.stem_proj = nn.Sequential(
            nn.Conv2d(stem_out_channels, bottleneck_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_dim),
            nn.Hardswish(inplace=True),
        )

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    PoolFormerBlock(bottleneck_dim),
                    ReparameterizedConv(bottleneck_dim, bottleneck_dim, num_branches=3),
                )
                for _ in range(num_blocks)
            ]
        )

        self.refine = nn.Sequential(
            nn.Conv2d(bottleneck_dim, bottleneck_dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_dim // 2),
            nn.Hardswish(inplace=True),
        )

        final_channels = self.downscale_factor * self.downscale_factor * num_classes
        self.decoder_proj = nn.Sequential(
            nn.Conv2d(bottleneck_dim // 2, final_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.Hardswish(inplace=True),
        )

        self.decoder = nn.PixelShuffle(self.downscale_factor)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_proj(x)

        for block in self.blocks:
            x = block(x)

        x = self.refine(x)

        x = self.decoder_proj(x)
        x = self.decoder(x)

        return x

    def switch_to_deploy(self):
        for block in self.blocks:
            if isinstance(block[1], ReparameterizedConv):
                block[1].switch_to_deploy()

        self.eval()


class ZeroFLOPNanoSegSmall(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.downscale_factor = 4
        self.num_classes = num_classes
        bottleneck_dim = 16
        num_blocks = 2
        self.stem = nn.PixelUnshuffle(self.downscale_factor)

        stem_out_channels = 3 * self.downscale_factor * self.downscale_factor
        self.stem_proj = nn.Sequential(
            nn.Conv2d(stem_out_channels, bottleneck_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_dim),
            nn.Hardswish(inplace=True),
        )

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    PoolFormerBlock(bottleneck_dim),
                    ReparameterizedConv(bottleneck_dim, bottleneck_dim, num_branches=3),
                )
                for _ in range(num_blocks)
            ]
        )

        self.refine = nn.Sequential(
            nn.Conv2d(bottleneck_dim, bottleneck_dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_dim // 2),
            nn.Hardswish(inplace=True),
        )

        final_channels = self.downscale_factor * self.downscale_factor * num_classes
        self.decoder_proj = nn.Sequential(
            nn.Conv2d(bottleneck_dim // 2, final_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.Hardswish(inplace=True),
        )

        self.decoder = nn.PixelShuffle(self.downscale_factor)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_proj(x)

        for block in self.blocks:
            x = block(x)

        x = self.refine(x)

        x = self.decoder_proj(x)
        x = self.decoder(x)

        return x

    def switch_to_deploy(self):
        for block in self.blocks:
            if isinstance(block[1], ReparameterizedConv):
                block[1].switch_to_deploy()

        self.eval()


class ZeroFLOPNanoSegMedium(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.downscale_factor = 4
        self.num_classes = num_classes
        bottleneck_dim = 18
        num_blocks = 2
        self.stem = nn.PixelUnshuffle(self.downscale_factor)

        stem_out_channels = 3 * self.downscale_factor * self.downscale_factor
        self.stem_proj = nn.Sequential(
            nn.Conv2d(stem_out_channels, bottleneck_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_dim),
            nn.Hardswish(inplace=True),
        )

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    PoolFormerBlock(bottleneck_dim),
                    ReparameterizedConv(bottleneck_dim, bottleneck_dim, num_branches=2),
                )
                for _ in range(num_blocks)
            ]
        )

        self.refine = nn.Sequential(
            nn.Conv2d(bottleneck_dim, bottleneck_dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_dim // 2),
            nn.Hardswish(inplace=True),
        )

        final_channels = self.downscale_factor * self.downscale_factor * num_classes
        self.decoder_proj = nn.Sequential(
            nn.Conv2d(bottleneck_dim // 2, final_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.Hardswish(inplace=True),
        )

        self.decoder = nn.PixelShuffle(self.downscale_factor)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_proj(x)

        for block in self.blocks:
            x = block(x)

        x = self.refine(x)

        x = self.decoder_proj(x)
        x = self.decoder(x)

        return x

    def switch_to_deploy(self):
        for block in self.blocks:
            if isinstance(block[1], ReparameterizedConv):
                block[1].switch_to_deploy()

        self.eval()


# Alias for backward compatibility
ZeroFLOPNanoSeg = ZeroFLOPNanoSegTiny

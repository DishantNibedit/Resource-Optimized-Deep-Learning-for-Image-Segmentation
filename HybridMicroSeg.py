import torch.nn as nn
import torch.nn.functional as F


class TinyTransformer(nn.Module):
    def __init__(self, dim, heads=2, mlp_dim=32):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.ReLU(inplace=True), nn.Linear(mlp_dim, dim)
        )

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class HybridMicroSeg(nn.Module):
    def __init__(self, num_classes=21, embed_dim=16):
        super().__init__()
        self.cnn_encoder = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 12, kernel_size=3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        self.transformer = nn.Sequential(
            TinyTransformer(embed_dim, heads=2, mlp_dim=32),
            TinyTransformer(embed_dim, heads=2, mlp_dim=32),
        )

        self.head = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, x):
        b, _, h, w = x.shape
        feat = self.cnn_encoder(x)

        feat_h, feat_w = feat.shape[2:]
        tokens = feat.flatten(2).transpose(1, 2)

        tokens = self.transformer(tokens)

        feat = tokens.transpose(1, 2).view(b, -1, feat_h, feat_w)

        x = self.head(feat)
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    def switch_to_deploy(self):
        pass

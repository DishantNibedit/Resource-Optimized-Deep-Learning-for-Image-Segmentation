import torch.nn as nn
import torch.nn.functional as F


class ESPNetv2(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        
        # Very small encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 3, 2, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(8, 12, 3, 2, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(12, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        
        # Simple dilated block
        self.dilated_block = nn.Sequential(
            nn.Conv2d(16, 16, 3, 1, 2, dilation=2, groups=4, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 20, 1, bias=False),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
        )
        
        # Simple decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(20, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(16, 12, 3, 1, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(12, 8, 3, 1, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        
        self.classifier = nn.Conv2d(8, num_classes, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        
        # Encoder
        x = self.encoder(x)
        
        # Dilated block
        x = self.dilated_block(x)
        
        # Decoder with upsampling
        x = self.decoder(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Classification
        x = self.classifier(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        
        return x

    def switch_to_deploy(self):
        pass

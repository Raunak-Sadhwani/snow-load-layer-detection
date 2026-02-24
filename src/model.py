# 1D U-Net for snow layer segmentation

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class ConvBlock1D(nn.Module):
    """Conv1D -> BatchNorm -> ReLU"""
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 3, padding: int = 1):
        super(ConvBlock1D, self).__init__()
        
        self.conv = nn.Conv1d(in_channels, out_channels, 
                             kernel_size=kernel_size, 
                             padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DownBlock1D(nn.Module):
    """Downsampling: 2x Conv -> MaxPool"""
    def __init__(self, in_channels: int, out_channels: int):
        super(DownBlock1D, self).__init__()
        
        self.conv1 = ConvBlock1D(in_channels, out_channels)
        self.conv2 = ConvBlock1D(out_channels, out_channels)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        skip = x  # Save for skip connection
        x = self.pool(x)
        return x, skip


class UpBlock1D(nn.Module):
    """Upsampling: Upsample -> Conv -> Concatenate with skip"""
    def __init__(self, in_channels: int, out_channels: int):
        super(UpBlock1D, self).__init__()
        
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = ConvBlock1D(in_channels, out_channels)
        self.conv2 = ConvBlock1D(out_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.upsample(x)
        
        # Handle slight size mismatches from upsampling
        if x.shape[-1] != skip.shape[-1]:
            x = F.pad(x, (0, skip.shape[-1] - x.shape[-1]))
        
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class UNet1D(nn.Module):
    """1D U-Net for semantic segmentation of radar echograms.
    
    4-level encoder-decoder with skip connections.
    Input: (batch, 1, depth_samples) -> Output: (batch, num_classes, depth_samples)
    """
    
    def __init__(self, in_channels: int = 1, 
                 num_classes: int = 6,
                 init_features: int = 32):
        super(UNet1D, self).__init__()
        
        self.num_classes = num_classes
        
        features = [init_features * (2 ** i) for i in range(5)]
        
        # Encoder
        self.down1 = DownBlock1D(in_channels, features[0])
        self.down2 = DownBlock1D(features[0], features[1])
        self.down3 = DownBlock1D(features[1], features[2])
        self.down4 = DownBlock1D(features[2], features[3])
        
        # Bottleneck
        self.bottleneck1 = ConvBlock1D(features[3], features[4])
        self.bottleneck2 = ConvBlock1D(features[4], features[4])
        
        # Decoder
        self.up1 = UpBlock1D(features[4] + features[3], features[3])
        self.up2 = UpBlock1D(features[3] + features[2], features[2])
        self.up3 = UpBlock1D(features[2] + features[1], features[1])
        self.up4 = UpBlock1D(features[1] + features[0], features[0])
        
        self.final_conv = nn.Conv1d(features[0], num_classes, 
                                    kernel_size=1, padding=0)
    
    def forward(self, x):
        x1, skip1 = self.down1(x)
        x2, skip2 = self.down2(x1)
        x3, skip3 = self.down3(x2)
        x4, skip4 = self.down4(x3)
        
        x = self.bottleneck1(x4)
        x = self.bottleneck2(x)
        
        x = self.up1(x, skip4)
        x = self.up2(x, skip3)
        x = self.up3(x, skip2)
        x = self.up4(x, skip1)
        
        return self.final_conv(x)


class UNet1DWithAttention(nn.Module):
    """U-Net with channel attention at bottleneck."""
    
    def __init__(self, in_channels: int = 1,
                 num_classes: int = 6,
                 init_features: int = 32,
                 reduction: int = 16):
        super(UNet1DWithAttention, self).__init__()
        
        self.unet = UNet1D(in_channels, num_classes, init_features)
        
        # Channel attention at bottleneck
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(init_features * 16, init_features * 16 // reduction, 
                     kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(init_features * 16 // reduction, init_features * 16,
                     kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.unet(x)


def print_model_summary(model: nn.Module, input_shape: tuple):
    """Print model architecture summary."""
    print("Model Architecture Summary")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    
    print(f"\nLayer Details:")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            print(f"  {name}: {module}")
    
    x = torch.randn(1, *input_shape)
    try:
        y = model(x)
        print(f"\nInput shape: {x.shape}")
        print(f"Output shape: {y.shape}")
    except Exception as e:
        print(f"Error during forward pass: {e}")


def example_create_model():
    model = UNet1D(in_channels=1, num_classes=6, init_features=32)
    print_model_summary(model, input_shape=(1, 256))
    
    x = torch.randn(4, 1, 256)
    y = model(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    return model


if __name__ == '__main__':
    model = example_create_model()

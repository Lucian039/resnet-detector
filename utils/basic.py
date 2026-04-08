import torch
import torch.nn as nn


class Conv(nn.Module):
    """基礎卷積模組 (Conv + BN + Activation)"""
    def __init__(self, c1, c2, k=1, s=1, p=None, act_type='lrelu', norm_type='BN', depthwise=False):
        super().__init__()
        padding = p if p is not None else k // 2
        groups = c1 if depthwise else 1
        self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2) if norm_type == 'BN' else nn.Identity()
        self.act = nn.LeakyReLU(0.1, inplace=True) if act_type == 'lrelu' else nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

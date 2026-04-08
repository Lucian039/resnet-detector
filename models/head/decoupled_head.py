import torch.nn as nn
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils.basic import Conv


class DecoupledHead(nn.Module):
    """解耦檢測頭 (Decoupled Detection Head)"""
    def __init__(self, cfg, in_dim, out_dim, num_classes=80):
        super().__init__()
        print('Head: Decoupled Head')
        self.in_dim = in_dim
        self.num_cls_head = cfg['num_cls_head']
        self.num_reg_head = cfg['num_reg_head']
        self.act_type = cfg['head_act']
        self.norm_type = cfg['head_norm']

        # 類別分支 (Classification Branch)
        cls_feats = []
        self.cls_out_dim = max(out_dim, num_classes)
        for i in range(cfg['num_cls_head']):
            if i == 0:
                cls_feats.append(
                    Conv(in_dim, self.cls_out_dim, k=3, p=1, s=1,
                         act_type=self.act_type,
                         norm_type=self.norm_type,
                         depthwise=cfg['head_depthwise'])
                )
            else:
                cls_feats.append(
                    Conv(self.cls_out_dim, self.cls_out_dim, k=3, p=1, s=1,
                         act_type=self.act_type,
                         norm_type=self.norm_type,
                         depthwise=cfg['head_depthwise'])
                )

        # 迴歸分支 (Regression Branch)
        reg_feats = []
        self.reg_out_dim = max(out_dim, 64)
        for i in range(cfg['num_reg_head']):
            if i == 0:
                reg_feats.append(
                    Conv(in_dim, self.reg_out_dim, k=3, p=1, s=1,
                         act_type=self.act_type,
                         norm_type=self.norm_type,
                         depthwise=cfg['head_depthwise'])
                )
            else:
                reg_feats.append(
                    Conv(self.reg_out_dim, self.reg_out_dim, k=3, p=1, s=1,
                         act_type=self.act_type,
                         norm_type=self.norm_type,
                         depthwise=cfg['head_depthwise'])
                )

        self.cls_feats = nn.Sequential(*cls_feats)
        self.reg_feats = nn.Sequential(*reg_feats)

    def forward(self, x):
        # x: (torch.Tensor) [B, C, H, W]
        cls_feats = self.cls_feats(x)
        reg_feats = self.reg_feats(x)
        return cls_feats, reg_feats


def build_head(cfg, in_dim, out_dim, num_classes=80):
    """構建檢測頭"""
    head = DecoupledHead(cfg, in_dim, out_dim, num_classes)
    return head

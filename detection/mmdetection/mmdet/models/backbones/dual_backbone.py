import torch
import torch.nn as nn
from mmdet.registry import MODELS
from mmpretrain.registry import MODELS as PRETRAIN_MODELS
from mmengine.model import BaseModule
from mmengine.runner import load_checkpoint
from mmpretrain.models import ConvNeXt, SwinTransformer
import pprint
import torch.nn.functional as F
import logging

# Self-attention block that preserves spatial dimensions.
class SelfAttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        """
        Expects in_channels = 2 * out_channels.
        Computes query, key, and value maps with 1×1 convolutions.
        """
        super().__init__()
        self.qkv_conv = nn.Conv2d(in_channels, out_channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.scale = out_channels ** -0.5

    def forward(self, x):
        B, _, H, W = x.size()  # x has shape [B, 2*c, H, W]
        qkv = self.qkv_conv(x)  # shape: [B, 3*c, H, W]
        q, k, v = torch.chunk(qkv, 3, dim=1)  # each: [B, c, H, W]

        # Flatten spatial dimensions.
        q = q.view(B, -1, H * W).permute(0, 2, 1)  # [B, H*W, c]
        k = k.view(B, -1, H * W).permute(0, 2, 1)  # [B, H*W, c]
        v = v.view(B, -1, H * W).permute(0, 2, 1)  # [B, H*W, c]

        # Compute scaled dot-product attention.
        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale  # [B, H*W, H*W]
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(attn, v)  # [B, H*W, c]

        # Reshape back to spatial dimensions.
        out = out.permute(0, 2, 1).contiguous().view(B, -1, H, W)
        out = self.proj(out)
        return out

@MODELS.register_module()
class DualBackbone(BaseModule):
    def __init__(self, 
                 backbone1,  # ConvNeXt
                 backbone2,  # Swin
                 fusion_type='add',
                 fusion_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        logger = logging.getLogger(__name__)
        logger.info("INITIALIZING MODEL DUAL BACKBONE")
        logger.info("backbone1: %s", pprint.pformat(backbone1))
        logger.info("backbone2: %s", pprint.pformat(backbone2))
                
        self.backbone1 = MODELS.build(backbone1)
        self.backbone2 = MODELS.build(backbone2)
        self.fusion_type = fusion_type
        
        # ConvNeXt base output channels at indices [1, 2, 3]
        self.convnext_channels = [256, 512, 1024]
        
        # Swin-B output channels at indices [1, 2, 3, 4]
        self.swin_channels = [256, 512, 1024, 1024]
        
        # Target channels for neck compatibility
        self.out_channels = [256, 512, 1024]
        
        # Adaptation layers for ConvNeXt
        self.adapt_convnext = nn.ModuleList([
            nn.Conv2d(in_c, out_c, kernel_size=1)
            for in_c, out_c in zip(self.convnext_channels, self.out_channels)
        ])
        
        # Adaptation layers for Swin
        self.adapt_swin = nn.ModuleList([
            nn.Conv2d(in_c, out_c, kernel_size=1)
            for in_c, out_c in zip(self.swin_channels[:-1], self.out_channels)  # Skip last output
        ])
        
        if fusion_type == 'attention':
            self.fusion_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(c * 2, c, kernel_size=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(c, c, kernel_size=1),
                    nn.Sigmoid()
                ) for c in self.out_channels
            ])
        elif fusion_type == 'concat':
            self.fusion_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(c * 2, c, kernel_size=1),
                    nn.SiLU(inplace=True),
                    nn.BatchNorm2d(c)
                ) for c in self.out_channels
            ])
        elif fusion_type == 'self_attention':
            self.fusion_layers = nn.ModuleList([
                SelfAttentionBlock(in_channels=c * 2, out_channels=c)
                for c in self.out_channels
            ])


    def init_weights(self):
        super().init_weights()
        # swin_checkpoint = 'work_dirs/rtmdet_l_swin_b_p6_4xb16-100e_coco_weed/epoch_100.pth'
        swin_checkpoint = 'ckpt_mae/swin_base_patch4_window12_384_22k.pth'
        convnext_checkpoint = None
        print("Loading ConvNeXt checkpoint from:", convnext_checkpoint)
        if convnext_checkpoint is not None:
            load_checkpoint(
                self.backbone1,
                convnext_checkpoint,
                strict=False,
                map_location='cpu'
            )
        print("Loading Swin checkpoint from:", swin_checkpoint)
        #torch.load(swin_checkpoint, map_location='cpu')
        if swin_checkpoint is not None:
            checkpoint = torch.load(swin_checkpoint, map_location='cpu')
            new_state_dict = {}
            for key, value in checkpoint.items():
                # If the key starts with "backbone.", remove it
                new_key = key.replace("backbone.", "") if key.startswith("backbone.") else key
                new_state_dict[new_key] = value
            # Now load new_state_dict into your model
            self.backbone2.load_state_dict(new_state_dict, strict=False)


    def forward(self, x):
        # Get features from both backbones
        feat1 = self.backbone1(x)  # ConvNeXt features
        feat2 = self.backbone2(x)  # Swin features
        
        # Adapt ConvNeXt features
        adapted_feat1 = [
            adapt(f) for adapt, f in zip(self.adapt_convnext, feat1)
        ]
        
        # Adapt Swin features (excluding the last output)
        adapted_feat2 = [
            adapt(f) for adapt, f in zip(self.adapt_swin, feat2[:-1])
        ]

        if self.fusion_type == 'add':
            return [f1 + f2 for f1, f2 in zip(adapted_feat1, adapted_feat2)]
            
        elif self.fusion_type == 'concat':
            return [
                fusion(torch.cat([f1, f2], dim=1))
                for fusion, f1, f2 in zip(self.fusion_layers, adapted_feat1, adapted_feat2)
            ]
            
        elif self.fusion_type == 'attention':
            fused_feats = []
            for attn, f1, f2 in zip(self.fusion_layers, adapted_feat1, adapted_feat2):
                combined = torch.cat([f1, f2], dim=1)
                attention_weights = attn(combined)
                fused = f1 * attention_weights + f2 * (1 - attention_weights)
                fused_feats.append(fused)
            return fused_feats
        
        elif self.fusion_type == 'self_attention':
            fused_feats = []
            for sa, f1, f2 in zip(self.fusion_layers, adapted_feat1, adapted_feat2):
                combined = torch.cat([f1, f2], dim=1)
                fused = sa(combined)
                fused_feats.append(fused)
            return fused_feats
        
        elif self.fusion_type == 'dot_product':
            fused_feats = []
            for f1, f2 in zip(adapted_feat1, adapted_feat2):
                # Normalize features along the channel dimension.
                f1_norm = F.normalize(f1, p=2, dim=1)
                f2_norm = F.normalize(f2, p=2, dim=1)
                # Compute dot-product similarity per spatial location: shape [B, 1, H, W]
                sim = torch.sum(f1_norm * f2_norm, dim=1, keepdim=True)
                # Map similarity from [-1, 1] to [0, 1].
                weight = (sim + 1) / 2
                # Fuse using the computed weights.
                fused = f1 * weight + f2 * (1 - weight)
                fused_feats.append(fused)
            return fused_feats


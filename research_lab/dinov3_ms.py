"""DINOv3 ConvNeXt-Tiny as a MultiScaleDetector backbone (fine stride-4 + context stride-8)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from experiments.baselines.multiscale_detector import MultiScaleDetector


class DinoV3MultiScale(MultiScaleDetector):
    def __init__(self, device, bank_size=4096, fine_bank_size=1024, seed=42):
        from timm import create_model
        backbone = create_model("convnext_tiny.dinov3_lvd1689m", pretrained=True, num_classes=0)
        super().__init__(device, bank_size, fine_bank_size, seed, backbone=backbone)

    @torch.inference_mode()
    def _feature_grids(self, batch):
        model = self.backbone
        batch = batch.to(device=self.device, non_blocking=True, memory_format=torch.channels_last)
        stem = model.stem(batch)                      # stride 4
        fine = model.stages[0](stem)                  # stride 4, 96
        s1 = model.stages[1](fine)                    # stride 8, 192
        s2 = model.stages[2](s1)                      # stride 16, 384
        context_fine = F.avg_pool2d(s1, kernel_size=3, stride=1, padding=1)
        context_coarse = F.interpolate(F.avg_pool2d(s2, kernel_size=3, stride=1, padding=1),
                                       size=context_fine.shape[-2:], mode="bilinear", align_corners=False)
        context = torch.cat((context_fine, context_coarse), dim=1)
        return fine.permute(0, 2, 3, 1), context.permute(0, 2, 3, 1)

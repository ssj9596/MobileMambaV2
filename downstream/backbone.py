"""Multi-scale MobileMambaV2 features for MMDetection and MMSegmentation."""
import torch
import torch.nn as nn

from model.mobilemambav2 import MobileMambaV2Backbone
from model.lib_mamba.ssm_factory import set_ssm_impl
from model.lib_mamba.runtime_config import set_mobilemamba_ssm_kwargs


class MobileMambaV2(nn.Module):
    """MobileMamba_V2 (mamba2_ss2d + window-attn) backbone for detection.

    3 stages -> outputs strides 16/32/64 (patch_embed already /16).
    out_indices select among the 3 stage outputs (0=blocks1, 1=blocks2, 2=blocks3).
    """

    def __init__(self,
                 ssm_impl='mamba2_ss2d',
                 ssm_d_state=64,
                 ssm_ratio=2,
                 ssm_d_conv=3,
                 ssm_chunk_size=32,
                 ssm_rmsnorm=True,
                 out_indices=(0, 1, 2),
                 pretrained=None,
                 strict_pretrained=True,
                 frozen_stages=-1,
                 norm_eval=True,
                 **mobilemamba_kwargs):
        super().__init__()
        # global runtime ssm config (same mechanism as V2 training scripts)
        set_ssm_impl(ssm_impl)
        set_mobilemamba_ssm_kwargs(
            d_state=ssm_d_state, ssm_ratio=ssm_ratio, d_conv=ssm_d_conv,
            chunk_size=ssm_chunk_size, rmsnorm=ssm_rmsnorm,
        )

        self.out_indices = tuple(out_indices)
        self.strict_pretrained = strict_pretrained
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval

        # build classification backbone, strip head (num_classes=0 -> Identity head)
        mobilemamba_kwargs.setdefault('ssm_ratio', ssm_ratio)
        self.model = MobileMambaV2Backbone(num_classes=0, distillation=False,
                                    **mobilemamba_kwargs)
        self.stages = [self.model.blocks1, self.model.blocks2, self.model.blocks3]

        self.init_weights(pretrained)
        self._freeze_stages()

    def init_weights(self, pretrained=None):
        if pretrained is None:
            return
        sd = torch.load(pretrained, map_location='cpu', weights_only=False)
        # Unwrap both native training checkpoints and raw distillation exports.
        if isinstance(sd, dict):
            for key in ('net_E', 'net', 'state_dict', 'model', 'student', 'backbone'):
                if key in sd and isinstance(sd[key], dict):
                    sd = sd[key]
                    break
        if not isinstance(sd, dict):
            raise TypeError(f'Unsupported checkpoint type: {type(sd).__name__}')
        changed = True
        while sd and changed:
            changed = False
            for prefix in ('module.', 'model.', 'student.', 'backbone.'):
                if all(k.startswith(prefix) for k in sd):
                    sd = {k[len(prefix):]: v for k, v in sd.items()}
                    changed = True
                    break
        # drop classification head keys (not used for detection)
        sd = {k: v for k, v in sd.items() if not k.startswith('head')}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        miss = [k for k in missing if not k.startswith('head')]
        print(f'[MobileMambaV2] loaded pretrained {pretrained}')
        print(f'[MobileMambaV2] missing={len(miss)} unexpected={len(unexpected)}')
        if miss:
            print(f'  missing(sample): {miss[:6]}')
        if unexpected:
            print(f'  unexpected(sample): {unexpected[:6]}')
        if self.strict_pretrained and (miss or unexpected):
            raise RuntimeError(
                'MobileMambaV2 backbone checkpoint mismatch: '
                f'missing={len(miss)}, unexpected={len(unexpected)}')

    def _freeze_stages(self):
        if self.frozen_stages < 0:
            return
        self.model.patch_embed.eval()
        for p in self.model.patch_embed.parameters():
            p.requires_grad = False
        for i in range(min(self.frozen_stages, len(self.stages))):
            self.stages[i].eval()
            for p in self.stages[i].parameters():
                p.requires_grad = False

    def forward(self, x):
        x = self.model.patch_embed(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)

    def train(self, mode=True):
        super().train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    m.eval()
        return self

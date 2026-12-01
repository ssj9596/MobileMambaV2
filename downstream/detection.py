from mmdet.models.dense_heads import SSDHead
from mmdet.registry import MODELS
from .efficientvit_fpn import EfficientViTFPN
from .backbone import MobileMambaV2

MODELS.register_module(module=MobileMambaV2)


@MODELS.register_module()
class MobileMambaSSDHead(SSDHead):
    """Use SSD softmax scoring in MMDetection 3.3 base-head prediction."""

    # SSD computes its classification loss directly. BaseDenseHead also checks
    # this attribute for an optional custom inference activation.
    loss_cls = None

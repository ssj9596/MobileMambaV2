from mmseg.registry import MODELS
from .backbone import MobileMambaV2

MODELS.register_module(module=MobileMambaV2)

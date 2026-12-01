import glob
import importlib

import torch
import torch.nn as nn
from timm.models._registry import is_model_in_modules
from timm.models._helpers import load_checkpoint
from timm.models.layers import set_layer_config
from timm.models._hub import load_model_config_from_hf
from timm.models._factory import parse_model_name
from util.registry import Registry
MODEL = Registry('Model')


def get_model(cfg_model):
	model_name = cfg_model.name
	model_kwargs = {k: v for k, v in cfg_model.model_kwargs.items()}
	model_fn = MODEL.get_module(model_name)
	checkpoint_path = model_kwargs.pop('checkpoint_path')
	ema = model_kwargs.pop('ema')
	strict = model_kwargs.pop('strict')
	pretrained = model_kwargs.pop('pretrained')

	# Route the CLI ratio override to the MobileMambaV2 constructor.
	if 'ssm_ratio' not in model_kwargs:
		_ssm_ratio = getattr(cfg_model, 'ssm_ratio', None)
		if _ssm_ratio is not None:
			model_kwargs['ssm_ratio'] = _ssm_ratio

	# Apply explicit SSM configuration from config (overrides env vars).
	ssm_impl = model_kwargs.pop('ssm_impl', '') or getattr(cfg_model, 'ssm_impl', '')
	if ssm_impl:
		from model.lib_mamba.ssm_factory import set_ssm_impl
		set_ssm_impl(ssm_impl)

	def _parse_optional_bool(value):
		if value is None or isinstance(value, bool):
			return value
		text = str(value).strip().lower()
		if text in ('1', 'true', 'yes', 'y', 'on'):
			return True
		if text in ('0', 'false', 'no', 'n', 'off'):
			return False
		return value

	ssm_runtime_key_map = {
		'ssm_d_state': 'd_state',
		'ssm_d_conv': 'd_conv',
		'ssm_headdim': 'headdim',
		'ssm_chunk_size': 'chunk_size',
		'ssm_ngroups': 'ngroups',
		'ssm_rmsnorm': 'rmsnorm',
		'ssm_pre_silu': 'pre_silu',
		'ssm_silu': 'pre_silu',
		'ssm_norm_before_gate': 'norm_before_gate',
		'ssm_bias': 'bias',
		'ssm_conv_bias': 'conv_bias',
		'ssm_use_mem_eff_path': 'use_mem_eff_path',
	}
	ssm_bool_keys = {
		'ssm_rmsnorm',
		'ssm_pre_silu',
		'ssm_silu',
		'ssm_norm_before_gate',
		'ssm_bias',
		'ssm_conv_bias',
		'ssm_use_mem_eff_path',
	}
	ssm_runtime_kwargs = {}
	for cfg_key, runtime_key in ssm_runtime_key_map.items():
		value = model_kwargs.pop(cfg_key, None)
		if value is None:
			value = getattr(cfg_model, cfg_key, None)
		if cfg_key in ssm_bool_keys:
			value = _parse_optional_bool(value)
		if value is not None:
			ssm_runtime_kwargs[runtime_key] = value
	from model.lib_mamba.runtime_config import set_mobilemamba_ssm_kwargs
	set_mobilemamba_ssm_kwargs(**ssm_runtime_kwargs)
	
	if model_name.startswith('timm_'):
		model_source, model_name = parse_model_name(model_name)
		pretrained_cfg = None
		if model_source == 'hf-hub':
			pretrained_cfg, model_name = load_model_config_from_hf(model_name)
		with set_layer_config(scriptable=None, exportable=None, no_jit=None):
			model = model_fn(pretrained=pretrained, pretrained_cfg=pretrained_cfg, **model_kwargs)
		if not pretrained and checkpoint_path:
			load_checkpoint(model, checkpoint_path, strict=strict)
	else:
		model = model_fn(**model_kwargs)
		if checkpoint_path:
			ckpt = torch.load(checkpoint_path, map_location='cpu')
			if 'net' in ckpt.keys() or 'net_E' in ckpt.keys():
				state_dict = ckpt['net_E' if ema else 'net']
			else:
				state_dict = ckpt
			if not strict:
				no_ft_keywords = model.no_ft_keywords()
				for no_ft_keyword in no_ft_keywords:
					del state_dict[no_ft_keyword]
				ft_head_keywords, num_classes = model.ft_head_keywords()
				for ft_head_keyword in ft_head_keywords:
					if state_dict[ft_head_keyword].shape[0] <= num_classes:
						del state_dict[ft_head_keyword]
					elif state_dict[ft_head_keyword].shape[0] == num_classes:
						continue
					else:
						state_dict[ft_head_keyword] = state_dict[ft_head_keyword][:num_classes]
			# load ckpt
			if isinstance(model, nn.Module):
				model.load_state_dict(state_dict, strict=strict)
			else:
				for sub_model_name, sub_state_dict in state_dict.items():
					sub_model = getattr(model, sub_model_name, None)
					sub_model.load_state_dict(sub_state_dict, strict=strict) if sub_model else None
	return model


from . import mobilemambav2
from .lib_teacher import tresnet_v2

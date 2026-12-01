import os
import random
import shutil
import copy
import importlib
from functools import partial
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import math
import time
try:
    from collections import Iterable
except ImportError:
	from collections.abc import Iterable
from timm.utils.agc import adaptive_clip_grad
from util.util import log_msg
from fvcore.nn import FlopCountAnalysis, flop_count_table
from timm.utils import NativeScaler, ApexScaler
from contextlib import suppress, contextmanager


def init_training(cfg):
	# ---------- cudnn ----------
	if not torch.cuda.is_available():
		raise RuntimeError('CUDA is required for classification training and evaluation.')
	torch.cuda.empty_cache()
	if cfg.trainer.cuda_deterministic:  # slower, more reproducible
		cudnn.deterministic = True
		cudnn.benchmark = False
	else:  # faster, less reproducible
		cudnn.deterministic = False
		cudnn.benchmark = True
	# ---------- dist ----------
	cfg.dist = True
	cfg.world_size, cfg.rank, cfg.local_rank = 1, 0, 0
	cfg.ngpus_per_node = torch.cuda.device_count()
	if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
		cfg.world_size = int(os.environ['WORLD_SIZE'])
		cfg.rank = int(os.environ["RANK"])
		cfg.local_rank = int(os.environ['LOCAL_RANK'])
		cfg.nnodes = cfg.world_size // cfg.ngpus_per_node
	elif 'SLURM_PROCID' in os.environ:
		cfg.rank = int(os.environ['SLURM_PROCID'])
		cfg.local_rank = cfg.rank % cfg.ngpus_per_node
		cfg.nnodes = cfg.world_size // cfg.ngpus_per_node
	else:
		cfg.dist = False
		cfg.nnodes = 1
	if cfg.dist:
		torch.cuda.set_device(cfg.local_rank)
		cfg.master = cfg.rank == cfg.logger_rank
		cfg.dist_backend = 'nccl'
		torch.distributed.init_process_group(backend=cfg.dist_backend, init_method=cfg.dist_url)
		torch.distributed.barrier()
	else:
		cfg.master = True
	# ---------- seed ----------
	seed = cfg.seed + cfg.local_rank
	np.random.seed(seed)
	random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	# ---------- dataset ----------
	if cfg.trainer.data.batch_size:
		cfg.trainer.data.batch_size_per_gpu = cfg.trainer.data.batch_size // cfg.world_size
		assert cfg.trainer.data.batch_size_per_gpu * cfg.world_size == cfg.trainer.data.batch_size
	else:
		cfg.trainer.data.batch_size = cfg.trainer.data.batch_size_per_gpu * cfg.world_size
	if cfg.trainer.data.batch_size_test:
		cfg.trainer.data.batch_size_per_gpu_test = cfg.trainer.data.batch_size_test // cfg.world_size
		assert cfg.trainer.data.batch_size_per_gpu_test * cfg.world_size == cfg.trainer.data.batch_size_test
	else:
		cfg.trainer.data.batch_size_test = cfg.trainer.data.batch_size_per_gpu_test * cfg.world_size
	cfg.trainer.data.num_workers = cfg.trainer.data.num_workers_per_gpu * cfg.world_size


def init_modules(modules, w_init='xavier_normal'):
	if w_init == "normal":
		_init = torch.nn.init.normal_
	elif w_init == "xavier_normal":
		_init = torch.nn.init.xavier_normal_
	elif w_init == "xavier_uniform":
		_init = torch.nn.init.xavier_uniform_
	elif w_init == "kaiming_normal":
		_init = torch.nn.init.kaiming_normal_
	elif w_init == "kaiming_uniform":
		_init = torch.nn.init.kaiming_uniform_
	elif w_init == "orthogonal":
		_init = torch.nn.init.orthogonal_
	else:
		raise NotImplementedError
	if isinstance(modules, Iterable):
		for m in modules:
			if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
				_init(m.weight)
				if m.bias is not None:
					torch.nn.init.zeros_(m.bias)
			if isinstance(m, (nn.LSTM, nn.GRU)):
				for name, param in m.named_parameters():
					if 'bias' in name:
						nn.init.zeros_(param)
					elif 'weight' in name:
						_init(param)


def trans_state_dict(state_dict, dist=True):
	state_dict_modify = dict()
	if dist:
		for k, v in state_dict.items():
			k = k if k.startswith('module') else 'module.'+k
			state_dict_modify[k] = v
	else:
		for k, v in state_dict.items():
			k = k[7:] if k.startswith('module') else k
			state_dict_modify[k] = v
	return state_dict_modify


def dispatch_clip_grad(parameters, value, mode='norm', norm_type=2.0):
	if mode == 'norm':
		torch.nn.utils.clip_grad_norm_(parameters, value, norm_type=norm_type)
	elif mode == 'value':
		torch.nn.utils.clip_grad_value_(parameters, value)
	elif mode == 'agc':
		adaptive_clip_grad(parameters, value, norm_type=norm_type)
	else:
		raise ValueError('invalid clip mode: {}'.format(mode))
	

def get_params(model, names):
	params = []
	for name in names:
		params.extend(list(model.__getattribute__(name).parameters()))
	return params


def get_timepc(cuda_synchronize=False):
	if torch.cuda.is_available() and cuda_synchronize:
		torch.cuda.synchronize()
	return time.perf_counter()


def set_requires_grad(model, requires_grad=False):
	for p in model.parameters():
		p.requires_grad = requires_grad


def _expand_group_dim(tensor, target_heads):
	if tensor.shape[2] == target_heads:
		return tensor
	if target_heads % tensor.shape[2] != 0:
		raise ValueError(
			f"Cannot expand group dim {tensor.shape[2]} to target heads {target_heads}."
		)
	factor = target_heads // tensor.shape[2]
	return (
		tensor.unsqueeze(3)
		.expand(*tensor.shape[:3], factor, tensor.shape[-1])
		.reshape(tensor.shape[0], tensor.shape[1], target_heads, tensor.shape[-1])
	)


@contextmanager
def _flops_safe_patches():
	"""Temporarily replace Triton-based Mamba2 ops with PyTorch fallbacks for FLOPs tracing.

	fvcore's FlopCountAnalysis uses torch.jit.trace which cannot handle Triton kernels.
	This context manager monkey-patches the problematic forward methods with pure-PyTorch
	equivalents so that tracing succeeds and FLOPs can be counted.
	"""
	originals = []

	def _patch(module_name, attr_name, replacement):
		try:
			module = importlib.import_module(module_name)
		except ImportError:
			return
		if not hasattr(module, attr_name):
			return
		originals.append((module, attr_name, getattr(module, attr_name)))
		setattr(module, attr_name, replacement)

	try:
		# Patch RMSNormGated.forward -> pure PyTorch RMSNorm
		try:
			from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as _RMSNormGated

			orig_rms_fwd = _RMSNormGated.forward

			def _pytorch_rms_norm_fwd(self, x, z=None):
				dtype = x.dtype
				x_fp32 = x.float()
				if z is not None and not self.norm_before_gate:
					z_fp32 = z.float()
					x_fp32 = x_fp32 * z_fp32 * torch.sigmoid(z_fp32)
				if self.group_size is not None:
					x_grouped = x_fp32.unflatten(-1, (-1, self.group_size))
					rstd = torch.rsqrt(x_grouped.pow(2).mean(-1, keepdim=True) + self.eps)
					x_fp32 = (x_grouped * rstd).flatten(-2)
				else:
					rstd = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
					x_fp32 = x_fp32 * rstd
				out = x_fp32 * self.weight.float()
				if self.bias is not None:
					out = out + self.bias.float()
				if z is not None and self.norm_before_gate:
					z_fp32 = z.float()
					out = out * z_fp32 * torch.sigmoid(z_fp32)
				return out.to(dtype)

			_RMSNormGated.forward = _pytorch_rms_norm_fwd
			originals.append((_RMSNormGated, 'forward', orig_rms_fwd))
		except ImportError:
			pass

		def _safe_chunk_scan_combined(
			x,
			dt,
			A,
			B,
			C,
			chunk_size,
			D=None,
			z=None,
			dt_bias=None,
			initial_states=None,
			seq_idx=None,
			cu_seqlens=None,
			dt_softplus=False,
			dt_limit=(0.0, float("inf")),
			return_final_states=False,
			return_varlen_states=False,
		):
			del chunk_size, A, initial_states, seq_idx, cu_seqlens, dt_limit
			dtype = x.dtype
			bsz, seqlen, nheads, headdim = x.shape
			B_exp = _expand_group_dim(B.float(), nheads)
			C_exp = _expand_group_dim(C.float(), nheads)
			d_state = B_exp.shape[-1]

			x_flat = x.float().reshape(bsz * seqlen * nheads, 1, headdim)
			B_mat = B_exp.reshape(bsz * seqlen * nheads, d_state, 1).expand(-1, d_state, headdim)
			state = torch.bmm(x_flat, B_mat.transpose(1, 2))
			C_mat = C_exp.reshape(bsz * seqlen * nheads, d_state, 1).expand(-1, d_state, headdim)
			out = torch.bmm(state, C_mat).reshape(bsz, seqlen, nheads, headdim)
			out = out / max(d_state, 1)

			dt_eff = dt.float()
			if dt_bias is not None:
				dt_eff = dt_eff + dt_bias.float().view(1, 1, -1)
			if dt_softplus:
				dt_eff = F.softplus(dt_eff)
			out = out * dt_eff.unsqueeze(-1)

			if D is not None:
				if D.dim() == 1:
					out = out + x.float() * D.float().view(1, 1, nheads, 1)
				else:
					out = out + x.float() * D.float().view(1, 1, nheads, headdim)

			if z is not None:
				out = out * F.silu(z.float())

			out = out.to(dtype)
			if return_final_states and return_varlen_states:
				final_states = x.new_zeros((bsz, nheads, headdim, d_state))
				varlen_states = x.new_zeros((bsz, nheads, headdim, d_state))
				return out, final_states, varlen_states
			if return_final_states:
				final_states = x.new_zeros((bsz, nheads, headdim, d_state))
				return out, final_states
			if return_varlen_states:
				varlen_states = x.new_zeros((bsz, nheads, headdim, d_state))
				return out, varlen_states
			return out

		for module_name in (
			"mamba_ssm.ops.triton.ssd_combined",
			"mamba_ssm.modules.mamba2",
			"model.lib_mamba.mamba2_ss2d",
		):
			_patch(module_name, "mamba_chunk_scan_combined", _safe_chunk_scan_combined)

		yield
	finally:
		for obj, attr, orig in reversed(originals):
			setattr(obj, attr, orig)


def print_networks(models, size, logger, measure_speed=False, speed_bs=256):
	import copy as _copy
	# Include scaled-dot-product attention in the FLOPs estimate.
	from util.flops import fvcore_flop_count_with_attention
	try:
		from model.mobilemamba.mobilemamba import replace_batchnorm
	except Exception:
		replace_batchnorm = None
	for model in models:
		result = '\n' + '-' * 36 + ' {} '.format(type(model).__name__) + '-' * 36 + '\n'
		# Report parameter and FLOP counts on a fused evaluation copy when available.
		try:
			fused = _copy.deepcopy(model).to('cpu').float().eval()
			if replace_batchnorm is not None:
				replace_batchnorm(fused)
		except Exception:
			fused = None

		ref = fused if fused is not None else model
		n_params = sum(p.numel() for p in ref.parameters()) / 1e6
		result += '[Params: {:.3f}M]\n'.format(n_params)

		try:
			# The reference wavelet path supports CPU tracing; the fast CUDA kernel does not.
			flops_model = fused if fused is not None else _copy.deepcopy(model).to('cpu').float().eval()
			for _m in flops_model.modules():
				if hasattr(_m, '_wavelet_impl'):
					_m._wavelet_impl = 'orig'
			with torch.no_grad():
				_, gflops = fvcore_flop_count_with_attention(
					flops_model, input_shape=(3, size, size),
					show_table=False, show_arch=False, verbose=False)
			result += '[GFLOPs: {:.3f}G]\n'.format(gflops)
		except Exception as exc:
			result += 'Skip FLOPs analysis: {}\n'.format(exc)
		# This is a short BF16 evaluation timing on the master rank, using the
		# model's current wavelet implementation. It is not training throughput.
		if measure_speed:
			try:
				dev = next(model.parameters()).device
				if dev.type == 'cuda':
					spd_model = _copy.deepcopy(model).eval()
					if replace_batchnorm is not None:
						replace_batchnorm(spd_model)
					spd_model = spd_model.to(device=dev, dtype=torch.bfloat16)
					x = torch.randn(speed_bs, 3, size, size, device=dev, dtype=torch.bfloat16)
					with torch.no_grad():
						for _ in range(10):
							spd_model(x)
						torch.cuda.synchronize()
						t0 = time.time()
						for _ in range(20):
							spd_model(x)
						torch.cuda.synchronize()
						spd = speed_bs * 20 / (time.time() - t0)
					result += '[Speed: {:.1f} img/s (bs={}, bf16)]\n'.format(spd, speed_bs)
					del x, spd_model
			except Exception as exc:
				result += 'Skip speed: {}\n'.format(exc)
		result += '-' * (72 + 2 + len(type(model).__name__))
		log_msg(logger, result)

def reduce_tensor(tensor, world_size, mode='sum', sum_avg=True, rank=0):
	if isinstance(tensor, torch.Tensor):
		tensor_ = tensor.detach()
		if tensor_.device == torch.device('cpu'):
			tensor_ = tensor_.cuda()
	else:
		tensor_ = torch.tensor(tensor).float().cuda()
	if world_size == 1:
		return tensor_
	if mode == 'sum':
		dist.barrier()
		dist.all_reduce(tensor_, op=torch.distributed.ReduceOp.SUM, )
		if sum_avg:
			tensor_ /= world_size
		tensor_out = tensor_
	elif mode == 'cat':
		size = [1] * len(tensor_.shape)
		size[0] = world_size
		tensor_out = torch.zeros_like(tensor_, dtype=tensor_.dtype, device=tensor_.device)
		tensor_out = tensor_out.repeat(size)
		B = tensor_.shape[0]
		tensor_out[rank * B:(rank+1) * B] = tensor_
		dist.barrier()
		dist.all_reduce(tensor_out, op=torch.distributed.ReduceOp.SUM, )
	elif mode == 'and':
		dist.barrier()
		dist.all_reduce(tensor_, op=torch.distributed.ReduceOp.BAND, )
		tensor_out = tensor_
	elif mode == 'or':
		dist.barrier()
		dist.all_reduce(tensor_, op=torch.distributed.ReduceOp.BOR, )
		tensor_out = tensor_
	else:
		raise 'invalid reduce mode: {}'.format(mode)
	return tensor_out


def distribute_bn(model, world_size, dist_bn):
	# ensure every node has the same running bn stats
	model = model.module if hasattr(model, 'module') else model
	for bn_name, bn_buf in model.named_buffers(recurse=True):
		if ('running_mean' in bn_name) or ('running_var' in bn_name):
			if dist_bn == 'reduce':
				# average bn stats across whole group
				torch.distributed.all_reduce(bn_buf, op=dist.ReduceOp.SUM)
				bn_buf /= float(world_size)
			elif dist_bn == 'broadcast':
				# broadcast bn stats from rank 0 to whole group
				torch.distributed.broadcast(bn_buf, 0)
			else:
				pass


def get_loss_scaler(scaler='native'):
	scaler_dict = {
		'none': None,
		'native': NativeScaler(),
		'apex': ApexScaler(),
	}
	return scaler_dict[scaler]


@contextmanager
def placeholder():
	yield


def get_autocast(autocast='native', ssm_impl=''):
	if not ssm_impl:
		ssm_impl = os.environ.get('MOBILEMAMBA_SSM_IMPL', '').strip().lower()
	use_bf16 = (
		autocast == 'native'
		and ssm_impl == 'mamba2_ss2d'
		and torch.cuda.is_available()
		and torch.cuda.is_bf16_supported()
	)
	autocast_dict = {
		'none': placeholder,
		'native': partial(torch.cuda.amp.autocast, dtype=torch.bfloat16) if use_bf16 else torch.cuda.amp.autocast,
		'apex': placeholder,
	}
	return autocast_dict[autocast]


def get_net_params(net, requires_grad=True):
	num_params = 0
	for param in net.parameters():
		if requires_grad and param.requires_grad:
			num_params += param.numel()
	return num_params

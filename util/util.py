import copy
import hashlib
import os
import sys
import time
import types
import logging
import shutil
import argparse
import torch
import wandb
from tensorboardX import SummaryWriter
from typing import Callable
from functools import partial
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision import datasets, transforms

def str2bool(v):
	if v.lower() in ('yes', 'true', 't', 'y', '1'):
		return True
	elif v.lower() in ('no', 'false', 'f', 'n', '0'):
		return False
	else:
		raise argparse.ArgumentTypeError('Unsupported value encountered.')


def makedirs(dirs, exist_ok=False):
	if not isinstance(dirs, list):
		dirs = [dirs]
	for dir in dirs:
		os.makedirs(dir, exist_ok=exist_ok)


def _get_wandb_run_id(logdir):
	run_id_path = os.path.join(logdir, 'wandb_run_id.txt')
	if os.path.isfile(run_id_path):
		with open(run_id_path) as f:
			run_id = f.read().strip()
		if run_id:
			return run_id
	run_id = hashlib.md5(os.path.abspath(logdir).encode('utf-8')).hexdigest()[:16]
	with open(run_id_path, 'w') as f:
		f.write(run_id + '\n')
	return run_id


def _get_wandb_run_name(cfg):
	run_name_path = os.path.join(cfg.logdir, 'wandb_run_name.txt')
	if os.path.isfile(run_name_path):
		with open(run_name_path) as f:
			run_name = f.read().strip()
		if run_name:
			return run_name

	explicit_name = str(getattr(cfg.trainer, 'run_name', '') or '').strip()
	run_name = explicit_name or os.path.basename(cfg.trainer.checkpoint.rstrip('/'))
	if not run_name:
		raise ValueError('Unable to determine W&B run name from trainer.run_name or trainer.checkpoint')

	ssm_impl = getattr(cfg.model, 'ssm_impl', '')
	if ssm_impl and not explicit_name:
		run_name = f'{run_name}_{ssm_impl}'

	with open(run_name_path, 'w') as f:
		f.write(run_name + '\n')
	return run_name
	
	
def _parse_Namespace(cfg, base_str=''):
	ret = {}
	if isinstance(cfg, types.ModuleType):
		return ret
	if hasattr(cfg, '__dict__'):
		for key, val in cfg.__dict__.items():
			if not key.startswith('_'):
				ret.update(_parse_Namespace(val, '{}.{}'.format(base_str, key).lstrip('.')))
	else:
		ret.update({base_str:cfg})
	return ret


def init_checkpoint(cfg):

	def rm_zero_size_file(path):
			files = os.listdir(path)
			for file in files:
				path = '{}/{}'.format(cfg.logdir, file)
				size = os.path.getsize(path)  # unit:B
				if os.path.isfile(path) and size < 8:
					os.remove(path)

	os.makedirs(cfg.trainer.checkpoint, exist_ok=True)
	if cfg.trainer.resume_dir:
		cfg.logdir = '{}/{}'.format(cfg.trainer.checkpoint, cfg.trainer.resume_dir)
		checkpoint_path = cfg.model.model_kwargs['checkpoint_path']
		if checkpoint_path == '':
			cfg.model.model_kwargs['checkpoint_path'] = '{}/latest_ckpt.pth'.format(cfg.logdir)
		else:
			cfg.model.model_kwargs['checkpoint_path'] = '{}/{}'.format(cfg.logdir, checkpoint_path.split('/')[-1])
		state_dict = torch.load(cfg.model.model_kwargs['checkpoint_path'], map_location='cpu')
		cfg.trainer.iter, cfg.trainer.epoch = state_dict['iter'], state_dict['epoch']
		cfg.trainer.topk_recorder = state_dict['topk_recorder']
	else:
		if cfg.master:
			logdir = '{}_{}_{}_{}'.format(cfg.trainer.name, cfg.model.name, cfg.data.type, time.strftime("%Y%m%d-%H%M%S"))
			cfg.logdir = '{}/{}'.format(cfg.trainer.checkpoint, logdir)
			os.makedirs(cfg.logdir, exist_ok=True)
			shutil.copy('{}.py'.format('/'.join(cfg.cfg_path.split('.'))), '{}/{}.py'.format(cfg.logdir, cfg.cfg_path.split('.')[-1]))
		else:
			cfg.logdir = None
		cfg.trainer.iter, cfg.trainer.epoch = 0, 0
		cfg.trainer.topk_recorder = dict()
		cfg.trainer.topk_recorder = dict(net_top1=[], net_top5=[], net_E_top1=[], net_E_top5=[])
	cfg.logger = get_logger(cfg) if cfg.master else None
	cfg.writer = SummaryWriter(log_dir=cfg.logdir, comment='') if cfg.master else None
	if cfg.master:
		wandb_project = getattr(cfg.trainer, 'wandb_project', 'MobileMamba')
		wandb_mode = os.environ.get('WANDB_MODE', 'online' if os.environ.get('WANDB_API_KEY') else 'offline')
		cfg_dict = _parse_Namespace(cfg)
		wandb_name = _get_wandb_run_name(cfg)
		wandb_id = _get_wandb_run_id(cfg.logdir)
		wandb.init(
			project=wandb_project,
			name=wandb_name,
			id=wandb_id,
			config=cfg_dict,
			dir=cfg.logdir,
			resume='allow',
			mode=wandb_mode,
		)
		log_msg(cfg.logger, f'==> wandb run: name={wandb_name} id={wandb_id}')
		log_msg(cfg.logger, f'==> wandb mode: {wandb_mode}')
	cfg.wandb = wandb if cfg.master else None
	log_msg(cfg.logger, f'==> Logging on master GPU: {cfg.logger_rank}')


def log_cfg(cfg):

	cfg_dict = _parse_Namespace(cfg)
	key_max_length = max(list(map(len, cfg_dict.keys())))
	excludes = ['writer.', 'logger.handlers']
	exclude_keys = []
	for k, v in cfg_dict.items():
		for exclude in excludes:
			if k.find(exclude) != -1:
				exclude_keys.append(k) if k not in exclude_keys else None
	cfg_str = ''
	for k, v in cfg_dict.items():
		if k in exclude_keys:
			continue
		cfg_str += ('{' + ':<{}'.format(key_max_length) + '} : {' + ':<{}'.format(key_max_length) + '}').format(k, str(v))
		cfg_str += '\n'
	cfg_str = cfg_str.strip()
	cfg.cfg_dict, cfg.cfg_str = cfg_dict, cfg_str
	log_msg(cfg.logger, f'==> ********** cfg ********** \n{cfg.cfg_str}')


def get_logger(cfg, mode='a+'):
	log_format = '%(asctime)s - %(message)s'
	logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')
	fh = logging.FileHandler('{}/log_{}.txt'.format(cfg.logdir, cfg.mode), mode=mode)
	fh.setFormatter(logging.Formatter(log_format))
	logger = logging.getLogger()
	logger.addHandler(fh)
	cfg.logger = logger
	return logger

def able(ret, mark=False, default=None):
	return ret if mark else default


def log_msg(logger, msg, level='info'):
	if logger is not None:
		if msg is not None and level == 'info':
			logger.info(msg)


class AvgMeter(object):
	def __init__(self, name, fmt=':f', show_name='val', add_name=''):
		self.name = name
		self.fmt = fmt
		self.show_name = show_name
		self.add_name = add_name
		self.reset()

	def reset(self):
		self.val = 0
		self.avg = 0
		self.sum = 0
		self.count = 0

	def update(self, val, n=1):
		self.val = val
		self.sum += val * n
		self.count += n
		self.avg = self.sum / self.count

	def __str__(self):
		fmtstr = '[{name} {' + self.show_name + self.fmt + '}'
		fmtstr += (' ({' + self.add_name + self.fmt + '})]' if self.add_name else ']')
		return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
	def __init__(self, meters, default_prefix=""):
		self.iter_fmtstr_iter = '{}: {:>3.2f}% [{}/{}]'
		self.iter_fmtstr_batch = ' [{:<.1f}/{:<3.1f}]'
		self.meters = meters
		self.default_prefix = default_prefix

	def get_msg(self, iter, iter_full, epoch=None, epoch_full=None, prefix=None):
		entries = [self.iter_fmtstr_iter.format(prefix if prefix else self.default_prefix, iter / iter_full * 100, iter, iter_full, epoch, epoch_full)]
		if epoch:
			entries += [self.iter_fmtstr_batch.format(epoch, epoch_full)]
		for meter in self.meters.values():
			entries.append(str(meter)) if meter.count > 0 else None
		return ' '.join(entries)


def get_log_terms(log_terms, default_prefix=''):
	terms = {}
	for t in log_terms:
		t = {k: v for k, v in t.items()}
		t_name = t['name']
		terms[t_name] = AvgMeter(**t)
	progress = ProgressMeter(terms, default_prefix=default_prefix)
	return terms, progress


def update_log_term(term, val, n, master):
	term.update(val, n) if term and master else None


def accuracy(output, target, topk=(1,)):
	maxk = max(topk)
	batch_size = target.size(0)
	_, pred = output.topk(maxk, 1, True, True)
	pred = pred.t()
	correct = pred.eq(target.reshape(1, -1).expand_as(pred))
	return [correct[:k].reshape(-1).float().sum(0) * 100. / batch_size for k in topk], [correct[:k].reshape(-1).float().sum(0) for k in topk] + [batch_size]


def get_timepc():
	if torch.cuda.is_available():
		torch.cuda.synchronize()
	return time.perf_counter()


def get_net_params(net):
	num_params = 0
	for param in net.parameters():
		if param.requires_grad:
			num_params += param.numel()
	return num_params / 1e6


def import_abspy(name="models", path="classification/"):
	import sys
	import importlib
	path = os.path.abspath(path)
	assert os.path.isdir(path)
	sys.path.insert(0, path)
	module = importlib.import_module(name)
	sys.path.pop(0)
	return module


# used for print flops
class FLOPs:
	@staticmethod
	def register_supported_ops():
		supported_ops = {
			"aten::gelu": None,  # as relu is in _IGNORED_OPS
			"aten::silu": None,  # as relu is in _IGNORED_OPS
			"aten::neg": None,  # as relu is in _IGNORED_OPS
			"aten::exp": None,  # as relu is in _IGNORED_OPS
			"aten::flip": None,  # as permute is in _IGNORED_OPS
		}
		return supported_ops

	@staticmethod
	def check_operations(model: torch.nn.Module, inputs=None, input_shape=(3, 224, 224)):
		from fvcore.nn.jit_analysis import _get_scoped_trace_graph, _named_modules_with_dup, Counter, JitModelAnalysis

		if inputs is None:
			assert input_shape is not None
			if len(input_shape) == 1:
				input_shape = (1, 3, input_shape[0], input_shape[0])
			elif len(input_shape) == 2:
				input_shape = (1, 3, *input_shape)
			elif len(input_shape) == 3:
				input_shape = (1, *input_shape)
			else:
				assert len(input_shape) == 4

			inputs = (torch.randn(input_shape).to(next(model.parameters()).device),)

		model.eval()

		flop_counter = JitModelAnalysis(model, inputs)
		flop_counter._ignored_ops = set()
		flop_counter._op_handles = dict()
		assert flop_counter.total() == 0  # make sure no operations supported
		print(flop_counter.unsupported_ops(), flush=True)
		print(f"supported ops {flop_counter._op_handles}; ignore ops {flop_counter._ignored_ops};", flush=True)

	@classmethod
	def fvcore_flop_count(cls, model: torch.nn.Module, inputs=None, input_shape=(3, 224, 224), show_table=True,
						  show_arch=False, verbose=True):
		supported_ops = cls.register_supported_ops()
		from fvcore.nn.parameter_count import parameter_count as fvcore_parameter_count
		from fvcore.nn.flop_count import flop_count, FlopCountAnalysis, _DEFAULT_SUPPORTED_OPS
		from fvcore.nn.print_model_statistics import flop_count_str, flop_count_table
		from fvcore.nn.jit_analysis import _IGNORED_OPS
		from fvcore.nn.jit_handles import get_shape, addmm_flop_jit

		if inputs is None:
			assert input_shape is not None
			if len(input_shape) == 1:
				input_shape = (1, 3, input_shape[0], input_shape[0])
			elif len(input_shape) == 2:
				input_shape = (1, 3, *input_shape)
			elif len(input_shape) == 3:
				input_shape = (1, *input_shape)
			else:
				assert len(input_shape) == 4

			inputs = (torch.randn(input_shape).to(next(model.parameters()).device),)

		model.eval()

		Gflops, unsupported = flop_count(model=model, inputs=inputs, supported_ops=supported_ops)

		flops_table = flop_count_table(
			flops=FlopCountAnalysis(model, inputs).set_op_handle(**supported_ops),
			max_depth=100,
			activations=None,
			show_param_shapes=True,
		)

		flops_str = flop_count_str(
			flops=FlopCountAnalysis(model, inputs).set_op_handle(**supported_ops),
			activations=None,
		)

		if show_arch:
			print(flops_str)

		if show_table:
			print(flops_table)

		params = fvcore_parameter_count(model)[""]
		flops = sum(Gflops.values())

		if verbose:
			print(Gflops.items())
			print("[GFlops: {:>6.3f}G]" "[Params: {:>6.3f}M]".format(flops, params / 1e6), flush=True)

		return params, flops

def get_val_dataloader(batch_size=64, root="./val", img_size=224, sequential=True):
	import torch.utils.data
	size = int((224 / 224) * img_size)
	transform = transforms.Compose([
		transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
		transforms.CenterCrop((img_size, img_size)),
		transforms.ToTensor(),
		transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
	])

	dataset = datasets.ImageFolder(root, transform=transform)
	if sequential:
		sampler = torch.utils.data.SequentialSampler(dataset)
	else:
		sampler = torch.utils.data.DistributedSampler(dataset)

	data_loader = torch.utils.data.DataLoader(
		dataset, sampler=sampler,
		batch_size=batch_size,
		shuffle=False,
		num_workers=0,
		pin_memory=True,
		drop_last=False
	)
	return data_loader

class Throughput:
    # default no amp in testing tp
    # copied from swin_transformer
    @staticmethod
    @torch.no_grad()
    def throughput(data_loader, model, logger=logging):
        model.eval()
        for idx, (images, _) in enumerate(data_loader):
            images = images.cuda(non_blocking=True)
            batch_size = images.shape[0]
            for i in range(50):
                model(images)
            torch.cuda.synchronize()
            logger.info(f"throughput averaged with 30 times")
            torch.cuda.reset_peak_memory_stats()
            tic1 = time.time()
            for i in range(30):
                model(images)
            torch.cuda.synchronize()
            tic2 = time.time()
            logger.info(f"batch_size {batch_size} throughput {30 * batch_size / (tic2 - tic1)}")
            logger.info(f"batch_size {batch_size} mem cost {torch.cuda.max_memory_allocated() / 1024 / 1024} MB")
            return

    @staticmethod
    @torch.no_grad()
    def throughputamp(data_loader, model, logger=logging):
        model.eval()

        for idx, (images, _) in enumerate(data_loader):
            images = images.cuda(non_blocking=True)
            batch_size = images.shape[0]
            for i in range(50):
                with torch.cuda.amp.autocast():
                    model(images)
            torch.cuda.synchronize()
            logger.info(f"throughput averaged with 30 times")
            torch.cuda.reset_peak_memory_stats()
            tic1 = time.time()
            for i in range(30):
                with torch.cuda.amp.autocast():
                    model(images)
            torch.cuda.synchronize()
            tic2 = time.time()
            logger.info(f"batch_size {batch_size} throughput {30 * batch_size / (tic2 - tic1)}")
            logger.info(f"batch_size {batch_size} mem cost {torch.cuda.max_memory_allocated() / 1024 / 1024} MB")
            return

    @staticmethod
    def testfwdbwd(data_loader, model, logger, amp=True):
        model.cuda().train()
        criterion = torch.nn.CrossEntropyLoss()

        for idx, (images, targets) in enumerate(data_loader):
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            batch_size = images.shape[0]
            for i in range(50):
                with torch.cuda.amp.autocast(enabled=amp):
                    out = model(images)
                    loss = criterion(out, targets)
                    loss.backward()
            torch.cuda.synchronize()
            logger.info(f"testfwdbwd averaged with 30 times")
            torch.cuda.reset_peak_memory_stats()
            tic1 = time.time()
            for i in range(30):
                with torch.cuda.amp.autocast(enabled=amp):
                    out = model(images)
                    loss = criterion(out, targets)
                    loss.backward()
            torch.cuda.synchronize()
            tic2 = time.time()
            logger.info(f"batch_size {batch_size} testfwdbwd {30 * batch_size / (tic2 - tic1)}")
            logger.info(f"batch_size {batch_size} mem cost {torch.cuda.max_memory_allocated() / 1024 / 1024} MB")
            return

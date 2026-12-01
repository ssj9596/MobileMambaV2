import glob
import importlib
import inspect
import torch
from torch.utils.data.distributed import DistributedSampler
import numpy as np

from util.registry import Registry
from timm.data.distributed_sampler import RepeatAugSampler
TRANSFORMS = Registry('Transforms')
DATA = Registry('Data')

files = glob.glob('data/[!_]*.py')
for file in files:
	model_lib = importlib.import_module(file.split('.')[0].replace('/', '.'))

from data.utils import get_transforms


_DATALOADER_SUPPORTS_IN_ORDER = (
	'in_order' in inspect.signature(torch.utils.data.DataLoader).parameters
)


def _get_loader_runtime_kwargs(cfg):
	num_workers = int(cfg.trainer.data.num_workers_per_gpu)
	kwargs = dict(
		num_workers=num_workers,
		pin_memory=bool(cfg.trainer.data.pin_memory),
		persistent_workers=(
			bool(cfg.trainer.data.persistent_workers) and num_workers > 0
		),
	)
	if num_workers <= 0:
		return kwargs

	prefetch_factor = getattr(cfg.trainer.data, 'prefetch_factor', None)
	if prefetch_factor is not None:
		prefetch_factor = int(prefetch_factor)
		if prefetch_factor <= 0:
			raise ValueError('trainer.data.prefetch_factor must be positive')
		kwargs['prefetch_factor'] = prefetch_factor

	in_order = getattr(cfg.trainer.data, 'in_order', None)
	if in_order is not None and _DATALOADER_SUPPORTS_IN_ORDER:
		kwargs['in_order'] = bool(in_order)
	return kwargs


def get_dataset(cfg):
	train_transforms = get_transforms(cfg, train=True, cfg_transforms=cfg.data.train_transforms)
	test_transforms = get_transforms(cfg, train=False, cfg_transforms=cfg.data.test_transforms)
	train_set = DATA.get_module(cfg.data.type)(cfg, train=True, transform=train_transforms)
	test_set = DATA.get_module(cfg.data.type)(cfg, train=False, transform=test_transforms)
	return train_set, test_set


def get_loader(cfg):
	train_set, test_set = get_dataset(cfg)
	if cfg.dist:
		if cfg.data.sampler == 'naive':
			sampler = DistributedSampler
		elif cfg.data.sampler == 'ra':
			sampler = RepeatAugSampler
		else:
			raise NotImplementedError("sampler '{}' is not implemented".format(cfg.data.sampler))
		train_sampler = sampler(train_set, shuffle=True)
		test_sampler = sampler(test_set, shuffle=False)

	else:
		train_sampler = None
		test_sampler = None
	loader_runtime_kwargs = _get_loader_runtime_kwargs(cfg)

	train_loader = torch.utils.data.DataLoader(dataset=train_set,
											   batch_size=cfg.trainer.data.batch_size_per_gpu,
											   shuffle=(train_sampler is None),
											   sampler=train_sampler,
											   drop_last=cfg.trainer.data.drop_last,
											   **loader_runtime_kwargs)
	test_loader = torch.utils.data.DataLoader(dataset=test_set,
											  batch_size=cfg.trainer.data.batch_size_per_gpu_test,
											  shuffle=False,
											  sampler=test_sampler,
											  drop_last=False,
											  **loader_runtime_kwargs)
	return train_loader, test_loader

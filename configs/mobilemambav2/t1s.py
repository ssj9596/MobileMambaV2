"""MobileMambaV2-T1 | ImageNet-1K | TResNet-L distillation."""

from argparse import Namespace as _Namespace
from torchvision.transforms import InterpolationMode as _InterpolationMode

seed = 42
size = 192
epoch_full = 1000
warmup_epochs = 20
test_start_epoch = 200
batch_size = 1024
lr = 0.0015
weight_decay = 0.05
nb_classes = 1000
ft = False

model = _Namespace()
model.name = 'MobileMambaV2'
model.model_kwargs = {
    'pretrained': False,
    'checkpoint_path': '',
    'ema': False,
    'strict': True,
    'num_classes': 1000,
    'img_size': 192,
    'embed_dim': [104, 200, 256],
    'depth': [1, 2, 2],
    'global_channels': [80, 112, 0],
    'local_channels': [16, 80, 240],
    'drop_path': 0.0,
    'ssm_ratio': 2,
    'local_attn_window': [6, 6, 3],
    'local_attn_pad_multiple': [16, 16, 16],
    'local_attn_heads': [1, 5, 15],
}
model.ssm_impl = 'mamba2_ss2d'
model.ssm_d_state = 64
model.ssm_ratio = 2
model.ssm_d_conv = 3
model.ssm_chunk_size = [64, 64, 16]
model.ssm_rmsnorm = True

data = _Namespace()
data.type = 'ImageFolderLMDB'
data.root = 'data/imagenet'
data.loader_type = 'pil'
data.sampler = 'naive'
data.nb_classes = 1000
data.train_transforms = [
    {
        'type': 'timm_create_transform',
        'input_size': 192,
        'is_training': True,
        'color_jitter': 0.4,
        'auto_augment': 'rand-m9-mstd0.5-inc1',
        'interpolation': 'random',
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
        're_prob': 0.25,
        're_mode': 'pixel',
        're_count': 1,
    },
]
data.test_transforms = [
    {'type': 'Resize', 'size': 219, 'interpolation': _InterpolationMode.BICUBIC},
    {'type': 'CenterCrop', 'size': 192},
    {'type': 'ToTensor'},
    {
        'type': 'Normalize',
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
        'inplace': True,
    },
]

optim = _Namespace()
optim.lr = 0.0015
optim.optim_kwargs = {
    'name': 'adamw',
    'betas': (0.9, 0.999),
    'eps': 1e-08,
    'weight_decay': 0.05,
    'amsgrad': False,
}

trainer = _Namespace()
trainer.name = 'CLSTrainer'
trainer.checkpoint = 'runs/t1s'
trainer.resume_dir = ''
trainer.cuda_deterministic = False
trainer.epoch_full = 1000
trainer.scheduler_kwargs = {
    'name': 'cosine',
    'lr_noise': None,
    'noise_pct': 0.67,
    'noise_std': 1.0,
    'noise_seed': 42,
    'lr_min': 1.5e-05,
    'warmup_lr': 1.5e-06,
    'warmup_iters': -1,
    'cooldown_iters': 0,
    'warmup_epochs': 20,
    'cooldown_epochs': 0,
    'use_iters': True,
    'patience_iters': 0,
    'patience_epochs': 0,
    'decay_iters': 0,
    'decay_epochs': 0,
    'cycle_decay': 0.1,
}

trainer.data = _Namespace()
trainer.data.batch_size = 1024
trainer.data.batch_size_per_gpu = None
trainer.data.batch_size_test = None
trainer.data.batch_size_per_gpu_test = 125
trainer.data.num_workers_per_gpu = 8
trainer.data.drop_last = True
trainer.data.pin_memory = True
trainer.data.persistent_workers = True
trainer.data.prefetch_factor = 4
trainer.data.in_order = False
trainer.mixup_kwargs = {
    'mixup_alpha': 0.8,
    'cutmix_alpha': 1.0,
    'cutmix_minmax': None,
    'prob': 1.0,
    'switch_prob': 0.5,
    'mode': 'batch',
    'correct_lam': True,
    'label_smoothing': 0.1,
    'num_classes': 1000,
}
trainer.scale_kwargs = {
    'n_scale': 0,
    'base_h': 192,
    'base_w': 192,
    'min_h': 160,
    'max_h': 320,
    'min_w': 160,
    'max_w': 320,
    'check_scale_div_factor': 32,
}
trainer.test_start_epoch = 200
trainer.test_per_epoch = 5
trainer.save_per_epoch = 15
trainer.find_unused_parameters = False
trainer.sync_BN = 'none'
trainer.dist_BN = ''
trainer.scaler = 'native'
trainer.ema = 0.9998
trainer.save_checkpoint = True
trainer.run_name = 'MobileMambaV2-T1s'

tea_model = _Namespace()
tea_model.name = 'tresnet_l_v2'
tea_model.model_kwargs = {
    'pretrained': False,
    'checkpoint_path': 'pretrained/tresnet_l_v2_83_9.pth',
    'ema': False,
    'strict': True,
    'num_classes': 1000,
}

loss = _Namespace()
loss.loss_terms = [
    {'type': 'SoftTargetCE', 'name': 'CE', 'lam': 1.0, 'fp32': True},
    {
        'type': 'CLSKDLoss',
        'name': 'KD',
        'cfg': tea_model,
        'lam': 5.0,
        'kd_type': 'soft',
        'tau': 1.0,
        'size': 224,
        'mean_t': (0, 0, 0),
        'std_t': (1, 1, 1),
        'mean_s': (0.485, 0.456, 0.406),
        'std_s': (0.229, 0.224, 0.225),
    },
]
loss.clip_grad = 5.0
loss.create_graph = False
loss.retain_graph = False

logging = _Namespace()
logging.log_terms_train = [
    {'name': 'batch_t', 'fmt': ':>5.3f', 'add_name': 'avg'},
    {'name': 'data_t', 'fmt': ':>5.3f'},
    {'name': 'optim_t', 'fmt': ':>5.3f'},
    {'name': 'lr', 'fmt': ':>7.6f'},
    {'name': 'CE', 'fmt': ':>5.3f', 'add_name': 'avg'},
    {'name': 'KD', 'fmt': ':>5.3f', 'add_name': 'avg'},
]
logging.log_terms_test = [
    {'name': 'batch_t', 'fmt': ':>5.3f', 'add_name': 'avg'},
    {'name': 'top1_cnt', 'fmt': ':>6.0f', 'show_name': 'sum'},
    {'name': 'top5_cnt', 'fmt': ':>6.0f', 'show_name': 'sum'},
    {'name': 'top_all', 'fmt': ':>6.0f', 'show_name': 'sum'},
]
logging.train_reset_log_per = 50
logging.train_log_per = 50
logging.test_log_per = 50

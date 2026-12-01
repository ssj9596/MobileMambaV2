import torch
from util.util import log_msg, update_log_term
from util.net import reduce_tensor
from timm.utils import dispatch_clip_grad

from ._base_trainer import BaseTrainer
from . import TRAINER


@TRAINER.register_module
class CLSTrainer(BaseTrainer):
	def __init__(self, cfg):
		super(CLSTrainer, self).__init__(cfg)

	def set_input(self, inputs):
		self.imgs = inputs['img'].cuda(non_blocking=True)
		self.targets = inputs['target'].cuda(non_blocking=True)
		self.bs = self.imgs.shape[0]
	
	def forward(self, net=None):
		net = net if net is not None else self.net
		self.outputs = net(self.imgs)
		if isinstance(self.outputs, (tuple, list)):
			self.outputs = {'out': self.outputs[0], 'out_kd': self.outputs[1]}
		elif not isinstance(self.outputs, dict):
			self.outputs = {'out': self.outputs, 'out_kd': self.outputs}
		
	def backward_term(self, loss_term, optim):
		optim.zero_grad()
		if self.loss_scaler:
			self.loss_scaler(loss_term, optim, clip_grad=self.cfg.loss.clip_grad, parameters=self.net.parameters(), create_graph=self.cfg.loss.create_graph)
		else:
			loss_term.backward(retain_graph=self.cfg.loss.retain_graph)
			if self.cfg.loss.clip_grad is not None:
				dispatch_clip_grad(self.net.parameters(), value=self.cfg.loss.clip_grad)
			optim.step()

	def optimize_parameters(self):
		if self.mixup_fn is not None:
			self.imgs, self.targets = self.mixup_fn(self.imgs, self.targets)
		with self.amp_autocast():
			self.forward()
			loss_ce = self.loss_terms['CE'](self.outputs['out'], self.targets)
			loss_kd = self.loss_terms['KD'](self.outputs['out_kd'], self.imgs) if self.loss_terms.get('KD', None) else 0
			loss = loss_ce + loss_kd
		self.backward_term(loss, self.optim)
		update_log_term(self.log_terms.get('CE'), reduce_tensor(loss_ce, self.world_size).clone().detach().item(), 1, self.master)
		update_log_term(self.log_terms.get('KD'), reduce_tensor(loss_kd, self.world_size).clone().detach().item(), 1, self.master)
		self._update_ema()

	@torch.no_grad()
	def test(self):
		tops = self.test_net(self.net, name='net')
		net_tops = tops
		self.is_best = True if len(self.topk_recorder['net_top1']) == 0 or tops[0] > max(self.topk_recorder['net_top1']) else False
		self.topk_recorder['net_top1'].append(tops[0])
		self.topk_recorder['net_top5'].append(tops[1])
		self.topk_recorder['net_epochs'].append(int(self.epoch))
		max_top1 = max(self.topk_recorder['net_top1'])
		max_top1_idx = self.topk_recorder['net_top1'].index(max_top1)
		max_top1_epoch = self.topk_recorder['net_epochs'][max_top1_idx]
		msg = 'Max [top1: {:>3.3f} (epoch: {})]'.format(
			max_top1, max_top1_epoch if max_top1_epoch is not None else 'unknown')
		if self.ema:
			tops = self.test_net(self.net_E, name='net_E')
			self.is_best_ema = True if len(self.topk_recorder['net_E_top1']) == 0 or tops[0] > max(
				self.topk_recorder['net_E_top1']) else False
			self.topk_recorder['net_E_top1'].append(tops[0])
			self.topk_recorder['net_E_top5'].append(tops[1])
			self.topk_recorder['net_E_epochs'].append(int(self.epoch))
			max_top1_ema = max(self.topk_recorder['net_E_top1'])
			max_top1_idx_ema = self.topk_recorder['net_E_top1'].index(max_top1_ema)
			max_top1_epoch_ema = self.topk_recorder['net_E_epochs'][max_top1_idx_ema]
			msg += ' [top1-ema: {:>3.3f} (epoch: {})]'.format(
				max_top1_ema, max_top1_epoch_ema if max_top1_epoch_ema is not None else 'unknown')
		log_msg(self.logger, msg)
		if self.wandb:
			log_data = {'Test/net_top1': net_tops[0], 'Test/net_top5': net_tops[1]}
			if self.ema:
				log_data['Test/net_E_top1'] = tops[0]
				log_data['Test/net_E_top5'] = tops[1]
			self.wandb.log(log_data, step=self.iter)

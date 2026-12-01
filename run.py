import argparse
from configs import get_cfg
from util.net import init_training
from util.util import init_checkpoint
from trainer import get_trainer


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('-c', '--cfg_path', default='configs/mobilemambav2/t2.py')
	parser.add_argument('-m', '--mode', default='train', choices=['train', 'test', 'test_net', 'ft'])
	parser.add_argument('--dist_url', default='env://', type=str, help='url used to set up distributed training')
	parser.add_argument('--logger_rank', default=0, type=int, help='GPU id to use.')
	parser.add_argument('opts', help='path.key=value', default=None, nargs=argparse.REMAINDER,)
	cfg_terminal = parser.parse_args()
	cfg = get_cfg(cfg_terminal)
	init_training(cfg)
	init_checkpoint(cfg)
	trainer = get_trainer(cfg)
	trainer.run()


if __name__ == '__main__':
	main()

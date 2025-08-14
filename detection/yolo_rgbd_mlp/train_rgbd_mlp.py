import argparse
import os
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .model import YOLORGBDWithMLP


class DummyRGBDDataset(Dataset):
	def __init__(self, length: int = 1000, img_size: Tuple[int, int] = (256, 256)):
		self.length = length
		self.h, self.w = img_size

	def __len__(self):
		return self.length

	def __getitem__(self, idx: int):
		# 4-channel input (RGBD), value range [0,1]
		x = torch.rand(4, self.h, self.w)
		# target 3D vector
		y = torch.randn(3)
		return x, y


def train(args):
	device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
	model = YOLORGBDWithMLP(in_channels=4, width=args.width, depth=args.depth, mlp_hidden=args.mlp_hidden, out_dim=3)
	model.to(device)

	dataset = DummyRGBDDataset(length=args.num_samples, img_size=(args.img_size, args.img_size))
	dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)

	# separate lr groups: YOLO(base_lr) vs others(other_lr)
	param_groups = model.parameter_groups(base_lr=args.base_lr, other_lr=args.other_lr)
	optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
	criterion = nn.MSELoss()

	model.train()
	for epoch in range(args.epochs):
		loss_sum = 0.0
		for x, y in dataloader:
			x = x.to(device)
			y = y.to(device)
			optimizer.zero_grad(set_to_none=True)
			pred = model(x)
			loss = criterion(pred, y)
			loss.backward()
			optimizer.step()
			loss_sum += loss.item() * x.size(0)
		avg_loss = loss_sum / len(dataset)
		print(f"epoch {epoch+1}/{args.epochs} - loss {avg_loss:.4f} - lr_yolo {optimizer.param_groups[0]['lr']} - lr_other {optimizer.param_groups[1]['lr']}")

	# export example forward with dummy input and save
	model.eval()
	dummy = torch.randn(1, 4, args.img_size, args.img_size, device=device)
	with torch.no_grad():
		out = model(dummy)
	print('example output:', out[0].tolist())


if __name__ == '__main__':
	p = argparse.ArgumentParser()
	p.add_argument('--img-size', type=int, default=256)
	p.add_argument('--batch-size', type=int, default=8)
	p.add_argument('--epochs', type=int, default=3)
	p.add_argument('--num-samples', type=int, default=128)
	p.add_argument('--width', type=float, default=0.5)
	p.add_argument('--depth', type=float, default=0.33)
	p.add_argument('--mlp-hidden', type=int, default=512)
	p.add_argument('--base-lr', type=float, default=1e-3, help='LR for YOLO backbone')
	p.add_argument('--other-lr', type=float, default=3e-3, help='LR for FPN + MLP head')
	p.add_argument('--weight-decay', type=float, default=0.05)
	p.add_argument('--cpu', action='store_true')
	args = p.parse_args()
	train(args)
import os
import math
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
	"""Conv2d + BatchNorm2d + Activation block."""
	def __init__(self, in_channels: int, out_channels: int, k: int = 1, s: int = 1, p: Optional[int] = None, g: int = 1, act: str = 'silu'):
		super().__init__()
		if p is None:
			p = (k - 1) // 2
		self.conv = nn.Conv2d(in_channels, out_channels, k, s, p, groups=g, bias=False)
		self.bn = nn.BatchNorm2d(out_channels)
		self.act = nn.SiLU(inplace=True) if act == 'silu' else nn.LeakyReLU(0.1, inplace=True)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
	"""Standard bottleneck with optional residual connection."""
	def __init__(self, in_channels: int, out_channels: int, shortcut: bool = True, e: float = 0.5):
		super().__init__()
		hidden = int(out_channels * e)
		self.cv1 = ConvBNAct(in_channels, hidden, 1, 1)
		self.cv2 = ConvBNAct(hidden, out_channels, 3, 1)
		self.add = shortcut and in_channels == out_channels

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		y = self.cv2(self.cv1(x))
		return x + y if self.add else y


class C3(nn.Module):
	"""YOLOv5-like C3 module with multiple Bottlenecks inside."""
	def __init__(self, in_channels: int, out_channels: int, n: int = 2):
		super().__init__()
		hidden = out_channels // 2
		self.cv1 = ConvBNAct(in_channels, hidden, 1, 1)
		self.cv2 = ConvBNAct(in_channels, hidden, 1, 1)
		self.cv3 = ConvBNAct(2 * hidden, out_channels, 1, 1)
		self.m = nn.Sequential(*[Bottleneck(hidden, hidden) for _ in range(n)])

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		y1 = self.m(self.cv1(x))
		y2 = self.cv2(x)
		return self.cv3(torch.cat([y1, y2], dim=1))


class YOLOBackbone4C(nn.Module):
	"""YOLO-like backbone that accepts 4-channel input (RGBD) and outputs 3 feature scales."""
	def __init__(self, in_channels: int = 4, width: float = 0.5, depth: float = 0.33):
		super().__init__()
		c1, c2, c3, c4, c5 = [max(16, int(x * width)) for x in (64, 128, 256, 512, 1024)]
		n = max(1, int(round(3 * depth)))
		self.stem = ConvBNAct(in_channels, c1, 3, 2)
		self.stage1 = nn.Sequential(
			ConvBNAct(c1, c2, 3, 2),  # 1/4
			C3(c2, c2, n=n),
		)
		self.stage2 = nn.Sequential(
			ConvBNAct(c2, c3, 3, 2),  # 1/8
			C3(c3, c3, n=n),
		)
		self.stage3 = nn.Sequential(
			ConvBNAct(c3, c4, 3, 2),  # 1/16
			C3(c4, c4, n=n),
		)
		self.stage4 = nn.Sequential(
			ConvBNAct(c4, c5, 3, 2),  # 1/32
			C3(c5, c5, n=n),
		)

		# record channels for external heads
		self.out_channels = (c3, c4, c5)

	def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
		x = self.stem(x)
		c2 = self.stage1(x)
		c3 = self.stage2(c2)
		c4 = self.stage3(c3)
		c5 = self.stage4(c4)
		return [c3, c4, c5]


class FPN(nn.Module):
	"""Top-down FPN with uniform channels at all levels."""
	def __init__(self, in_channels: List[int], out_channels: int):
		super().__init__()
		c3, c4, c5 = in_channels
		self.l5 = ConvBNAct(c5, out_channels, 1, 1)
		self.l4 = ConvBNAct(c4, out_channels, 1, 1)
		self.l3 = ConvBNAct(c3, out_channels, 1, 1)
		self.smooth4 = ConvBNAct(out_channels, out_channels, 3, 1)
		self.smooth3 = ConvBNAct(out_channels, out_channels, 3, 1)

	def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
		c3, c4, c5 = feats
		p5 = self.l5(c5)
		p4 = self.l4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode='nearest')
		p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='nearest')
		p4 = self.smooth4(p4)
		p3 = self.smooth3(p3)
		return [p3, p4, p5]


class PyramidPooling(nn.Module):
	"""Global average pooling per FPN level, then concatenation."""
	def forward(self, pyramids: List[torch.Tensor]) -> torch.Tensor:
		pooled = [F.adaptive_avg_pool2d(p, 1).flatten(1) for p in pyramids]
		return torch.cat(pooled, dim=1)


class PyramidMLPHead(nn.Module):
	"""MLP mapping concatenated pyramid features to a 3D vector."""
	def __init__(self, concat_dim: int, hidden_dim: int = 512, out_dim: int = 3, dropout: float = 0.0):
		super().__init__()
		self.fc1 = nn.Linear(concat_dim, hidden_dim)
		self.act = nn.SiLU(inplace=True)
		self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
		self.fc2 = nn.Linear(hidden_dim, out_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.fc1(x)
		x = self.act(x)
		x = self.dropout(x)
		x = self.fc2(x)
		return x


class ImageProjectionHead(nn.Module):
	"""Project each FPN map to a 1-channel image and upsample to input size."""
	def __init__(self, in_channels: int):
		super().__init__()
		self.to_img_p3 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)
		self.to_img_p4 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)
		self.to_img_p5 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)

	def forward(self, pyramids: List[torch.Tensor], out_hw: Tuple[int, int]) -> List[torch.Tensor]:
		H, W = out_hw
		p3, p4, p5 = pyramids
		im3 = torch.sigmoid(F.interpolate(self.to_img_p3(p3), size=(H, W), mode='bilinear', align_corners=False))
		im4 = torch.sigmoid(F.interpolate(self.to_img_p4(p4), size=(H, W), mode='bilinear', align_corners=False))
		im5 = torch.sigmoid(F.interpolate(self.to_img_p5(p5), size=(H, W), mode='bilinear', align_corners=False))
		return [im3, im4, im5]


class YOLORGBD_PyramidMLP(nn.Module):
	"""
	Standalone model:
	- 4-channel input (RGBD)
	- YOLO-like backbone (width/depth multipliers)
	- FPN pyramid features (3 levels)
	- Project 3 pyramid levels to 1-channel images (upsampled to input size)
	- Global pooled pyramid features -> MLP head -> 3D vector
	- parameter_groups(base_lr, other_lr) for split learning rates
	"""
	def __init__(self, in_channels: int = 4, width: float = 0.5, depth: float = 0.33, mlp_hidden: int = 512, out_dim: int = 3):
		super().__init__()
		self.backbone = YOLOBackbone4C(in_channels=in_channels, width=width, depth=depth)
		c3, c4, c5 = self.backbone.out_channels
		fpn_out = max(16, c3 // 2)
		self.fpn = FPN([c3, c4, c5], out_channels=fpn_out)
		self.pool = PyramidPooling()
		self.head = PyramidMLPHead(concat_dim=3 * fpn_out, hidden_dim=mlp_hidden, out_dim=out_dim)
		self.img_head = ImageProjectionHead(in_channels=fpn_out)

	def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
		B, C, H, W = x.shape
		pyramids = self.fpn(self.backbone(x))
		processed_images = self.img_head(pyramids, (H, W))  # list of 3 images, each [B,1,H,W]
		pooled = self.pool(pyramids)
		vector3d = self.head(pooled)
		return {
			"images": processed_images,
			"vector": vector3d,
		}

	def parameter_groups(self, base_lr: float, other_lr: float) -> List[Dict]:
		yolo_params = list(self.backbone.parameters())
		other_params = list(self.fpn.parameters()) + list(self.pool.parameters()) + list(self.head.parameters()) + list(self.img_head.parameters())
		return [
			{"params": yolo_params, "lr": base_lr},
			{"params": other_params, "lr": other_lr},
		]

	def load_backbone_partial(self, state_dict: Dict[str, torch.Tensor]) -> int:
		"""Load matching keys from an external state_dict into the backbone only. Returns number of loaded tensors."""
		own = self.backbone.state_dict()
		loaded = 0
		for k, v in state_dict.items():
			if k.startswith('backbone.'):
				bk = k[len('backbone.') :]
				if bk in own and own[bk].shape == v.shape:
					own[bk] = v
					loaded += 1
			elif k in own and own[k].shape == v.shape:
				own[k] = v
				loaded += 1
		self.backbone.load_state_dict(own, strict=False)
		return loaded


def _test_once():
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	model = YOLORGBD_PyramidMLP(in_channels=4, width=0.5, depth=0.33, mlp_hidden=256, out_dim=3).to(device)
	print('model params:', sum(p.numel() for p in model.parameters())/1e6, 'M')

	# dummy batch
	B, H, W = 2, 224, 224
	x = torch.randn(B, 4, H, W, device=device)
	out = model(x)
	imgs = out["images"]
	vec = out["vector"]
	print('processed images:', [im.shape for im in imgs])
	print('vector:', vec.shape)

	# demonstrate split learning rates
	param_groups = model.parameter_groups(base_lr=1e-4, other_lr=3e-4)
	optimizer = torch.optim.AdamW(param_groups, weight_decay=0.05)
	criterion = nn.MSELoss()
	y = torch.randn(B, 3, device=device)
	loss = criterion(vec, y)
	optimizer.zero_grad(set_to_none=True)
	loss.backward()
	optimizer.step()
	print('step ok. lr_yolo=', optimizer.param_groups[0]['lr'], ' lr_other=', optimizer.param_groups[1]['lr'])

	# save first sample's processed images as .npy
	try:
		import numpy as np  # for saving images
		save_dir = os.path.join(os.getcwd(), 'rgbd_debug')
		os.makedirs(save_dir, exist_ok=True)
		for i, im in enumerate(imgs):
			arr = im[0].detach().cpu().numpy()  # [1,H,W]
			np.save(os.path.join(save_dir, f'processed_{i}.npy'), arr)
		print('saved processed images to', save_dir)
	except Exception as e:
		print('skip saving images:', e)


if __name__ == '__main__':
	_test_once()
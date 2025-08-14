import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
	def __init__(self, in_channels: int, out_channels: int, k: int = 1, s: int = 1, p: int = None, g: int = 1, act: str = 'silu'):
		super().__init__()
		if p is None:
			p = (k - 1) // 2
		self.conv = nn.Conv2d(in_channels, out_channels, k, s, p, groups=g, bias=False)
		self.bn = nn.BatchNorm2d(out_channels)
		self.act = nn.SiLU(inplace=True) if act == 'silu' else nn.LeakyReLU(0.1, inplace=True)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.act(self.bn(self.conv(x)))


class C3(nn.Module):
	"""YOLOv5-like C3 block with residual bottlenecks."""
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


class Bottleneck(nn.Module):
	def __init__(self, in_channels: int, out_channels: int, shortcut: bool = True, e: float = 0.5):
		super().__init__()
		hidden = int(out_channels * e)
		self.cv1 = ConvBNAct(in_channels, hidden, 1, 1)
		self.cv2 = ConvBNAct(hidden, out_channels, 3, 1)
		self.add = shortcut and in_channels == out_channels

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		y = self.cv2(self.cv1(x))
		return x + y if self.add else y


class YOLOBackbone4C(nn.Module):
	"""A minimal YOLO-like backbone that accepts 4-channel input (RGBD)."""
	def __init__(self, in_channels: int = 4, width: float = 0.5, depth: float = 0.33):
		super().__init__()
		c1, c2, c3, c4, c5 = [max(16, int(x * width)) for x in (64, 128, 256, 512, 1024)]
		n = max(1, int(round(3 * depth)))
		self.stem = ConvBNAct(in_channels, c1, 3, 2)
		self.stage1 = nn.Sequential(
			ConvBNAct(c1, c2, 3, 2),
			C3(c2, c2, n=n),
		)
		self.stage2 = nn.Sequential(
			ConvBNAct(c2, c3, 3, 2),
			C3(c3, c3, n=n),
		)
		self.stage3 = nn.Sequential(
			ConvBNAct(c3, c4, 3, 2),
			C3(c4, c4, n=n),
		)
		self.stage4 = nn.Sequential(
			ConvBNAct(c4, c5, 3, 2),
			C3(c5, c5, n=n),
		)

	def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
		x = self.stem(x)
		c2 = self.stage1(x)  # 1/4
		c3 = self.stage2(c2) # 1/8
		c4 = self.stage3(c3) # 1/16
		c5 = self.stage4(c4) # 1/32
		return [c3, c4, c5]


class FPN(nn.Module):
	"""Standard top-down FPN with uniform channel dimension across pyramid levels."""
	def __init__(self, channels: List[int], out_channels: int):
		super().__init__()
		c3, c4, c5 = channels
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
	"""Global aggregates from multi-scale pyramid features."""
	def __init__(self):
		super().__init__()

	def forward(self, pyramids: List[torch.Tensor]) -> torch.Tensor:
		pooled = [F.adaptive_avg_pool2d(p, 1).flatten(1) for p in pyramids]
		return torch.cat(pooled, dim=1)


class PyramidMLPHead(nn.Module):
	"""MLP head that consumes concatenated pyramid features and outputs a 3D vector."""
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


class YOLORGBDWithMLP(nn.Module):
	"""End-to-end model: 4-channel backbone -> FPN -> global pool -> MLP -> 3D vector."""
	def __init__(self, in_channels: int = 4, width: float = 0.5, depth: float = 0.33, mlp_hidden: int = 512, out_dim: int = 3):
		super().__init__()
		self.backbone = YOLOBackbone4C(in_channels=in_channels, width=width, depth=depth)
		c1, c2, c3, c4, c5 = [max(16, int(x * width)) for x in (64, 128, 256, 512, 1024)]
		fpn_out = max(16, c3 // 2)
		self.fpn = FPN([c3, c4, c5], out_channels=fpn_out)
		self.pool = PyramidPooling()
		self.head = PyramidMLPHead(concat_dim=3 * fpn_out, hidden_dim=mlp_hidden, out_dim=out_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		pyramids = self.fpn(self.backbone(x))
		x = self.pool(pyramids)
		return self.head(x)

	def parameter_groups(self, base_lr: float, other_lr: float) -> List[Dict]:
		"""Create two param groups: one for YOLO backbone with base_lr, one for FPN+head with other_lr."""
		yolo_params = list(self.backbone.parameters())
		other_params = list(self.fpn.parameters()) + list(self.pool.parameters()) + list(self.head.parameters())
		return [
			{"params": yolo_params, "lr": base_lr},
			{"params": other_params, "lr": other_lr},
		]
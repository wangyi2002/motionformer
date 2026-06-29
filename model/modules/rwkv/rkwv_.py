"""Minimal RWKV implementation (RWKV-4 style) for reference/experiments.

Shapes:
  - Input: (B, T, C)
  - Output: (B, T, C)
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _time_shift(x: torch.Tensor) -> torch.Tensor:
	"""Shift sequence by one step: x[:, t-1] for t>0, zeros for t=0."""
	return F.pad(x, (0, 0, 1, 0))[:, :-1, :]


_WKV_CUDA_MODULE: Optional[object] = None
_WKV_CUDA_AVAILABLE: Optional[bool] = None


def _get_wkv_cuda_module(t_max: int) -> Optional[object]:
	global _WKV_CUDA_MODULE, _WKV_CUDA_AVAILABLE
	if _WKV_CUDA_AVAILABLE is False:
		return None
	if _WKV_CUDA_MODULE is not None:
		return _WKV_CUDA_MODULE
	if not torch.cuda.is_available():
		_WKV_CUDA_AVAILABLE = False
		return None

	try:
		from torch.utils.cpp_extension import load
		module_dir = os.path.dirname(__file__)
		cuda_dir = os.path.join(module_dir, "cuda")
		sources = [os.path.join(cuda_dir, "wkv_op.cpp"), os.path.join(cuda_dir, "wkv_cuda.cu")]
		_WKV_CUDA_MODULE = load(
			name="wkv",
			sources=sources,
			verbose=True,
			extra_cuda_cflags=[
				"-res-usage",
				"--maxrregcount 60",
				"--use_fast_math",
				"-O3",
				"-Xptxas -O3",
				f"-DTmax={t_max}",
			],
		)
		_WKV_CUDA_AVAILABLE = True
		return _WKV_CUDA_MODULE
	except Exception:
		_WKV_CUDA_AVAILABLE = False
		return None


class _WKV(torch.autograd.Function):
	@staticmethod
	def forward(ctx, B: int, T: int, C: int, w: torch.Tensor, u: torch.Tensor, k: torch.Tensor, v: torch.Tensor, module: object) -> torch.Tensor:
		ctx.B = B
		ctx.T = T
		ctx.C = C
		ctx.module = module
		assert k.is_cuda
		assert T <= int(os.environ.get("RWKV_TMAX", "1024"))

		w = -torch.exp(w.contiguous())
		u = u.contiguous()
		k = k.contiguous()
		v = v.contiguous()
		ctx.save_for_backward(w, u, k, v)
		y = torch.empty((B, T, C), device="cuda", memory_format=torch.contiguous_format)
		module.forward(B, T, C, w, u, k, v, y)
		return y

	@staticmethod
	def backward(ctx, gy: torch.Tensor):
		B = ctx.B
		T = ctx.T
		C = ctx.C
		module = ctx.module
		w, u, k, v = ctx.saved_tensors
		gw = torch.zeros((B, C), device="cuda").contiguous()
		gu = torch.zeros((B, C), device="cuda").contiguous()
		gk = torch.zeros((B, T, C), device="cuda").contiguous()
		gv = torch.zeros((B, T, C), device="cuda").contiguous()
		module.backward(B, T, C, w, u, k, v, gy.contiguous(), gw, gu, gk, gv)
		gw = torch.sum(gw, dim=0)
		gu = torch.sum(gu, dim=0)
		return (None, None, None, gw, gu, gk, gv, None)


def _run_wkv_cuda(k: torch.Tensor, v: torch.Tensor, time_decay: torch.Tensor, time_first: torch.Tensor) -> Optional[torch.Tensor]:
	B, T, C = k.shape
	if T > int(os.environ.get("RWKV_TMAX", "1024")):
		return None

	module = _get_wkv_cuda_module(int(os.environ.get("RWKV_TMAX", "1024")))
	if module is None:
		return None

	input_dtype = k.dtype
	if input_dtype not in (torch.float32,):
		k = k.float()
		v = v.float()
		time_decay = time_decay.float()
		time_first = time_first.float()

	out = _WKV.apply(B, T, C, time_decay, time_first, k, v, module)
	if input_dtype != out.dtype:
		out = out.to(input_dtype)
	return out


class TimeMix(nn.Module):
	"""RWKV TimeMix block."""

	def __init__(self, n_embd: int):
		super().__init__()
		self.n_embd = n_embd

		self.time_mix_k = nn.Parameter(torch.rand(n_embd))
		self.time_mix_v = nn.Parameter(torch.rand(n_embd))
		self.time_mix_r = nn.Parameter(torch.rand(n_embd))

		self.time_decay = nn.Parameter(torch.zeros(n_embd))
		self.time_first = nn.Parameter(torch.zeros(n_embd))

		self.key = nn.Linear(n_embd, n_embd, bias=False)
		self.value = nn.Linear(n_embd, n_embd, bias=False)
		self.receptance = nn.Linear(n_embd, n_embd, bias=False)
		self.output = nn.Linear(n_embd, n_embd, bias=False)

		self._reset_parameters()

	def _reset_parameters(self) -> None:
		nn.init.uniform_(self.time_mix_k, 0.0, 1.0)
		nn.init.uniform_(self.time_mix_v, 0.0, 1.0)
		nn.init.uniform_(self.time_mix_r, 0.0, 1.0)

		# Use negative values for time_decay (more stable)
		with torch.no_grad():
			self.time_decay.copy_(torch.linspace(0, 3, self.n_embd))
			self.time_first.copy_(torch.zeros_like(self.time_first))

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x_shift = _time_shift(x)
		xk = x * self.time_mix_k + x_shift * (1 - self.time_mix_k)
		xv = x * self.time_mix_v + x_shift * (1 - self.time_mix_v)
		xr = x * self.time_mix_r + x_shift * (1 - self.time_mix_r)

		k = self.key(xk)
		v = self.value(xv)
		r = torch.sigmoid(self.receptance(xr))

		
		wkv = _run_wkv_cuda(k, v, self.time_decay, self.time_first)
		return self.output(r * wkv)


class ChannelMix(nn.Module):
	"""RWKV ChannelMix block."""

	def __init__(self, n_embd: int, hidden_mult: int = 4):
		super().__init__()
		self.n_embd = n_embd
		self.hidden = hidden_mult * n_embd
		
		self.time_mix_k = nn.Parameter(torch.rand(n_embd))
		self.time_mix_r = nn.Parameter(torch.rand(n_embd))

		self.key = nn.Linear(n_embd, self.hidden, bias=False)
		self.receptance = nn.Linear(n_embd, n_embd, bias=False)
		self.value = nn.Linear(self.hidden, n_embd, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x_shift = _time_shift(x)
		xk = x * self.time_mix_k + x_shift * (1 - self.time_mix_k)
		xr = x * self.time_mix_r + x_shift * (1 - self.time_mix_r)

		k = self.key(xk)
		k = torch.relu(k) ** 2
		r = torch.sigmoid(self.receptance(xr))
		return r * self.value(k)


class RWKVBlock(nn.Module):
	"""One RWKV block: TimeMix + ChannelMix."""

	def __init__(self, n_embd: int, hidden_mult: int = 4):
		super().__init__()
		self.ln1 = nn.LayerNorm(n_embd)
		self.ln2 = nn.LayerNorm(n_embd)
		self.time_mixer = TimeMix(n_embd)
		self.channel_mixer = ChannelMix(n_embd, hidden_mult=hidden_mult)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = x + self.time_mixer(self.ln1(x))
		x = x + self.channel_mixer(self.ln2(x))
		return x


class RWKVModel(nn.Module):
	"""A minimal RWKV model for (B, T, C) inputs."""

	def __init__(self, n_embd: int, n_layers: int, hidden_mult: int = 4):
		super().__init__()
		self.n_embd = n_embd
		self.n_layers = n_layers

		self.blocks = nn.ModuleList(
			[RWKVBlock(n_embd, hidden_mult=hidden_mult) for _ in range(n_layers)]
		)
		self.ln_out = nn.LayerNorm(n_embd)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		for block in self.blocks:
			x = block(x)
		return self.ln_out(x)


def _demo_run() -> None:
	device = "cuda" if torch.cuda.is_available() else "cpu"
	print(f"[rwkv_demo] device={device}")
	B, T, C = 2, 16, 64
	model = RWKVModel(n_embd=C, n_layers=2).to(device)
	model.eval()

	x = torch.randn(B, T, C, device=device)
	with torch.no_grad():
		y = model(x)

	print(f"[rwkv_demo] output shape={tuple(y.shape)}")
	if device == "cuda":
		module = _get_wkv_cuda_module(int(os.environ.get("RWKV_TMAX", "1024")))
		print(f"[rwkv_demo] wkv_cuda_available={module is not None}")
	else:
		print("[rwkv_demo] wkv_cuda_available=False (cpu)")


if __name__ == "__main__":
	_demo_run()
	


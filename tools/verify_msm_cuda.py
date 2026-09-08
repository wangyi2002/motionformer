#!/usr/bin/env python3
"""Real Mamba2 CUDA verification. Exits nonzero if CUDA is unavailable.

python tools/verify_msm_cuda.py
python tools/verify_msm_cuda.py --config /path/to/local.yaml --batch-size 4

The optional config performs one full-model forward/backward on synthetic data,
using the supplied architecture and direction. It is not a training experiment.
"""

import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_mam(bidirectional, fused):
    from model.modules.mamba import MAM

    kwargs = dict(d_model=128, mode='temporal', device='cuda',
                  temporal_bidirectional=bidirectional, use_mem_eff_path=fused)
    baseline = MAM(**kwargs, temporal_msm=False).cuda().eval()
    candidate = MAM(**kwargs, temporal_msm=True).cuda().eval()
    mismatch = candidate.load_state_dict(baseline.state_dict(), strict=False)
    assert mismatch.missing_keys == ['mamba2.in_proj.previous_weight'], mismatch
    assert not mismatch.unexpected_keys, mismatch
    assert torch.count_nonzero(candidate.mamba2.in_proj.previous_weight) == 0

    u = torch.randn(1, 243, 17, 128, device='cuda', requires_grad=True)
    v = u.detach().clone().requires_grad_()
    expected, actual = baseline(u), candidate(v)
    torch.testing.assert_close(actual, expected, rtol=5e-4, atol=5e-5)
    probe = torch.randn_like(expected) / expected.numel() ** 0.5
    (expected * probe).sum().backward()
    (actual * probe).sum().backward()
    torch.testing.assert_close(v.grad, u.grad, rtol=5e-4, atol=5e-5)
    candidate_parameters = dict(candidate.named_parameters())
    for name, parameter in baseline.named_parameters():
        other = candidate_parameters[name]
        if parameter.grad is None:
            assert other.grad is None, name
        else:
            torch.testing.assert_close(other.grad, parameter.grad, rtol=5e-4, atol=5e-5,
                                       msg=lambda msg: name + ': ' + msg)
    grad = candidate.mamba2.in_proj.previous_weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0
    with torch.no_grad():
        candidate.mamba2.in_proj.previous_weight.normal_(std=0.01)
        changed = candidate(v.detach())
    assert (changed - actual.detach()).abs().max() > 1e-7
    print(f'PASS actual MAM: T=243, C=128, bidirectional={bidirectional}, fused={fused}', flush=True)


def check_full_model(config_path, batch_size):
    import yaml
    from utils.learning import load_model

    config = SimpleNamespace(**yaml.safe_load(Path(config_path).read_text(encoding='utf-8')))
    if not getattr(config, 'mamba_temporal_msm', True):
        raise ValueError('Full-model smoke requires mamba_temporal_msm: true (or omitted)')
    if hasattr(config, 'mamba_mlp_ratio'):
        print('NOTE: inherited branch ignores mamba_mlp_ratio; mlp_ratio remains active.', flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    model = load_model(config).cuda().train()
    temporal = [m for m in model.modules() if getattr(m, 'mode', None) == 'temporal'
                and m.__class__.__name__ == 'MAM']
    assert temporal and all(m.temporal_msm for m in temporal)
    assert all(m.temporal_bidirectional == getattr(config, 'mamba_temporal_bidirectional', True)
               for m in temporal)
    expected_count = max(config.n_layers - 8, 0)
    assert len(temporal) == expected_count
    x = torch.randn(batch_size, config.n_frames, config.num_joints, config.dim_in, device='cuda')
    torch.cuda.reset_peak_memory_stats()
    out = model(x)
    assert out.shape == (batch_size, config.n_frames, config.num_joints, config.dim_out)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    for m in temporal:
        g = m.mamba2.in_proj.previous_weight.grad
        assert g is not None and torch.isfinite(g).all()
    torch.cuda.synchronize()
    print(f'PASS full-model synthetic forward/backward: shape={tuple(x.shape)}, '
          f'MSM modules={len(temporal)}, peak allocated GiB='
          f'{torch.cuda.max_memory_allocated() / 2**30:.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not torch.cuda.is_available():
        parser.exit(2, 'NOT RUN: real Mamba2 verification requires CUDA and mamba_ssm.\n')
    import mamba_ssm
    print(f'torch={torch.__version__}, mamba_ssm={getattr(mamba_ssm, "__version__", "unknown")}, '
          f'GPU={torch.cuda.get_device_name()}', flush=True)
    torch.manual_seed(73)
    for fused in (True, False):
        for bidirectional in (False, True):
            check_mam(bidirectional, fused)
    if args.config:
        check_full_model(args.config, args.batch_size)


if __name__ == '__main__':
    main()

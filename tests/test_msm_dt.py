"""CPU checks for the actual MSM projection (no Mamba/CUDA dependency)."""

import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from model.modules.msm_dt import MotionAwareDtProjection


class TestMotionAwareDt(unittest.TestCase):
    def make_pair(self, dim=16, heads=4):
        torch.manual_seed(73)
        base = nn.Linear(dim, 3 * dim + heads, bias=False).double()
        msm = MotionAwareDtProjection.from_linear(copy.deepcopy(base), heads)
        return base, msm

    def test_initial_output_input_and_shared_weight_gradients(self):
        for length in (1, 17, 243):
            for dim, heads in ((16, 2), (128, 4), (256, 8)):
                with self.subTest(length=length, dim=dim):
                    base, msm = self.make_pair(dim, heads)
                    u = torch.randn(2, length, dim, dtype=torch.double, requires_grad=True)
                    v = u.detach().clone().requires_grad_()
                    y, z = base(u), msm(v)
                    torch.testing.assert_close(y, z, rtol=0, atol=0)
                    probe = torch.randn_like(y)
                    (y * probe).sum().backward()
                    (z * probe).sum().backward()
                    torch.testing.assert_close(u.grad, v.grad, rtol=0, atol=0)
                    torch.testing.assert_close(base.weight.grad, msm.weight.grad, rtol=0, atol=0)
                    g = msm.previous_weight.grad
                    self.assertTrue(torch.isfinite(g).all())
                    if length > 1:
                        self.assertGreater(g.abs().max().item(), 0)

    def test_matches_explicit_left_padded_conv_after_training(self):
        base, msm = self.make_pair()
        with torch.no_grad():
            msm.previous_weight.normal_()
        u = torch.randn(2, 17, 16, dtype=torch.double, requires_grad=True)
        v = u.detach().clone().requires_grad_()
        previous = msm.previous_weight.detach().clone().requires_grad_()
        current = msm.weight[-4:].detach().clone().requires_grad_()
        kernel = torch.stack((previous, current), dim=-1)
        reference = F.conv1d(F.pad(v.transpose(1, 2), (1, 0)), kernel).transpose(1, 2)
        actual = msm(u)[..., -4:]
        torch.testing.assert_close(actual, reference)
        probe = torch.randn_like(actual)
        (actual * probe).sum().backward()
        (reference * probe).sum().backward()
        torch.testing.assert_close(u.grad, v.grad)
        torch.testing.assert_close(msm.previous_weight.grad, previous.grad)
        torch.testing.assert_close(msm.weight.grad[-4:], current.grad)
        # Other packed branches are unchanged even with nonzero MSM weights.
        torch.testing.assert_close(msm(u)[..., :-4], base(u)[..., :-4], rtol=0, atol=0)

    def test_no_future_leakage_and_zero_left_boundary(self):
        base, msm = self.make_pair()
        with torch.no_grad():
            msm.previous_weight.fill_(0.5)
        u = torch.randn(2, 17, 16, dtype=torch.double)
        changed = u.clone()
        changed[:, 8:] += 100
        torch.testing.assert_close(msm(u)[:, :8], msm(changed)[:, :8], rtol=0, atol=0)
        torch.testing.assert_close(msm(u)[:, 0], base(u)[:, 0], rtol=0, atol=0)

    def test_reverse_scan_uses_next_original_frame(self):
        base, msm = self.make_pair()
        with torch.no_grad():
            msm.previous_weight.normal_()
        u = torch.randn(2, 17, 16, dtype=torch.double)
        actual = msm(u.flip(1)).flip(1)[..., -4:]
        next_term = F.pad(F.linear(u[:, 1:], msm.previous_weight), (0, 0, 0, 1))
        expected = base(u)[..., -4:] + next_term
        torch.testing.assert_close(actual, expected)

    def test_preserves_rng_parameter_identity_and_checkpoint_roundtrip(self):
        base = nn.Linear(16, 52, bias=False)
        rng = torch.get_rng_state().clone()
        msm = MotionAwareDtProjection.from_linear(base, 4)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIs(msm.weight, base.weight)
        with torch.no_grad():
            msm.previous_weight.normal_()
        other = MotionAwareDtProjection.from_linear(nn.Linear(16, 52, bias=False), 4)
        other.load_state_dict(msm.state_dict(), strict=True)
        u = torch.randn(2, 7, 16)
        torch.testing.assert_close(msm(u), other(u), rtol=0, atol=0)

    def test_optimizer_updates_previous_kernel(self):
        _, msm = self.make_pair()
        optimizer = torch.optim.SGD(msm.parameters(), lr=0.01)
        u = torch.randn(2, 9, 16, dtype=torch.double)
        before = msm(u).detach()
        msm(u)[..., -4:].square().mean().backward()
        optimizer.step()
        self.assertGreater(msm.previous_weight.abs().max().item(), 0)
        self.assertFalse(torch.equal(before, msm(u)))

    def test_cpu_autocast(self):
        base = nn.Linear(128, 772, bias=False)
        msm = MotionAwareDtProjection.from_linear(copy.deepcopy(base), 4)
        u = torch.randn(2, 17, 128)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            expected, actual = base(u), msm(u)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            loss = actual.float().square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(msm.previous_weight.grad).all())

    def test_rejects_flattened_or_empty_input(self):
        _, msm = self.make_pair()
        for u in (torch.zeros(4, 16), torch.zeros(2, 0, 16)):
            with self.assertRaises(ValueError):
                msm(u)


if __name__ == '__main__':
    unittest.main()

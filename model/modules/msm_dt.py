"""MSM-01: causal two-frame dt projection without replacing Mamba2's SSD.

The last ``nheads`` rows of Mamba2.in_proj are the current-frame dt kernel.
Adding a zero-initialized previous-frame kernel is exactly a bias-free causal
Conv1d(kernel_size=2), while keeping the original packed projection and weights.
Mamba2 still applies its own dt_bias and softplus, exactly once.
"""

import torch
from torch import nn
from torch.nn import functional as F


class MotionAwareDtProjection(nn.Linear):
    """Packed [z, x, B, C, dt] projection with a previous-frame dt term.

    Construct with from_linear(). Parameters ``weight`` and ``bias`` keep their
    original names/objects; the only new parameter is ``previous_weight``.
    Whole sequences [batch, time, channels] are required. Streaming inference
    with cached state or flattened packed sequences is not supported: the
    caller must supply the preceding frame if that functionality is added.
    """

    @classmethod
    def from_linear(cls, projection, nheads):
        if isinstance(projection, cls):
            raise ValueError("MSM is already installed on this projection")
        if not isinstance(projection, nn.Linear):
            raise TypeError("MSM requires a standard nn.Linear in_proj")
        if not 0 < nheads < projection.out_features:
            raise ValueError("Invalid dt head count for packed projection")
        # Do not call Linear.__init__: it would consume RNG and replace the
        # baseline initialization. Existing parameters are deliberately reused.
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.in_features = projection.in_features
        result.out_features = projection.out_features
        result.nheads = nheads
        result.weight = projection.weight
        result.bias = projection.bias
        result.previous_weight = nn.Parameter(
            projection.weight.new_zeros(nheads, projection.in_features)
        )
        result.train(projection.training)
        return result

    def forward(self, u):
        if u.ndim != 3 or u.shape[1] == 0:
            raise ValueError("MSM expects a nonempty [batch, time, channels] sequence")
        projected = F.linear(u, self.weight, self.bias)
        # Project T-1 previous frames and prepend zero logits: no right/future
        # padding and no additional dt bias. Works for T=1 as well.
        previous = F.linear(u[:, :-1], self.previous_weight)
        previous = F.pad(previous, (0, 0, 1, 0))
        dt = projected[..., -self.nheads:] + previous
        return torch.cat((projected[..., :-self.nheads], dt), dim=-1)

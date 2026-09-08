#!/usr/bin/env python3
"""Parameter and analytical MAC counter for the mamba2 branch.

This script does not execute a model forward pass, so it does not depend on a
profiler being able to trace Mamba2's Triton/CUDA fused kernels.

Two totals are reported:

1. conventional MACs: Linear, Conv, dense matmul/einsum operations that are
   normally included in model-complexity tables. Elementwise operations,
   normalization, activations, softmax, top-k, exp and cumsum are excluded.
2. strict MACs: conventional MACs plus an equivalent linear-recurrence count
   for the Mamba2 SSD state update and state readout, 2 * S * d_inner * d_state.

The counter follows the actual mamba2 branch behavior, including:

- two Mamba2 executions for a bidirectional temporal MAM (shared parameters),
- dense O(T^2) work in DynamicTemporalGCN (top-k is applied after dense scores),
- DynamicGCN, input GCNs, Attention, MLP and regression-head operations.

Run from the repository root, for example:

    python tools/profile_mamba2_complexity.py \
        --config configs/h36m/MotionAGFormer-base.yaml

Add ``--json complexity.json`` to save the complete machine-readable report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple


GIGA = 1_000_000_000
MEGA = 1_000_000


@dataclass
class LayerReport:
    index: int
    spatial_mixer: str
    temporal_mixer: str
    parameters: int
    conventional_macs: int
    ssd_macs: int

    @property
    def strict_macs(self) -> int:
        return self.conventional_macs + self.ssd_macs


def _weight_numel(module: Any) -> int:
    weight = getattr(module, "weight", None)
    return int(weight.numel()) if weight is not None else 0


def _module_parameters(module: Any) -> int:
    return sum(int(p.numel()) for p in module.parameters() if p.requires_grad)


def _add(target: MutableMapping[str, int], **values: int) -> None:
    for key, value in values.items():
        target[key] += int(value)


def _linear_macs(module: Any, tokens: int) -> int:
    """MACs for a Linear/1x1 projection; bias additions are not MACs."""
    return tokens * _weight_numel(module)


def _mixer_name(mixer: Any) -> str:
    name = mixer.__class__.__name__
    if name == "MAM":
        direction = "bi" if (
            getattr(mixer, "mode", "") == "temporal"
            and getattr(mixer, "temporal_bidirectional", False)
        ) else "uni"
        return f"Mamba2-{getattr(mixer, 'mode', '?')}({direction})"
    if name == "Attention":
        return f"Attention-{getattr(mixer, 'mode', '?')}"
    return name


def _profile_attention(
    mixer: Any,
    frames: int,
    joints: int,
    categories: MutableMapping[str, int],
) -> None:
    tokens = frames * joints
    dim = int(mixer.qkv.in_features)

    linear = _linear_macs(mixer.qkv, tokens) + _linear_macs(mixer.proj, tokens)
    mode = str(mixer.mode)
    if mode == "spatial":
        # QK^T and attention @ V, for every frame.
        quadratic = 2 * frames * joints * joints * dim
    elif mode == "temporal":
        # QK^T and attention @ V, for every joint.
        quadratic = 2 * joints * frames * frames * dim
    else:
        raise ValueError(f"Unsupported Attention mode: {mode!r}")

    _add(
        categories,
        attention_linear=linear,
        attention_quadratic=quadratic,
    )


def _profile_dynamic_spatial_gcn(
    mam: Any,
    frames: int,
    joints: int,
    categories: MutableMapping[str, int],
) -> None:
    gcn = mam.gcn
    dim = int(mam.d_model)

    # einsum('bcj,jk->bck'): T batches of J x J mixing for every channel.
    adjacency_mix = frames * dim * joints * joints
    # Depthwise Conv1d: each convolution weight is used at every joint/frame.
    depthwise_conv = frames * joints * _weight_numel(gcn.conv)
    _add(
        categories,
        dynamic_spatial_gcn=adjacency_mix + depthwise_conv,
    )


def _profile_dynamic_temporal_gcn(
    mam: Any,
    frames: int,
    joints: int,
    categories: MutableMapping[str, int],
) -> None:
    gcn = mam.temporal_gcn
    tokens = frames * joints
    dim = int(mam.d_model)
    query_dim = int(gcn.query.out_features)

    projections = (
        _linear_macs(gcn.query, tokens)
        + _linear_macs(gcn.key, tokens)
        + _linear_macs(gcn.value, tokens)
    )
    # The implementation builds a dense T x T score matrix before top-k, and
    # performs the final aggregation with a dense tensor as well.
    scores = joints * frames * frames * query_dim
    aggregation = joints * frames * frames * dim
    _add(
        categories,
        dynamic_temporal_gcn=projections + scores + aggregation,
    )


def _profile_mamba2_core(
    mam: Any,
    frames: int,
    joints: int,
    categories: MutableMapping[str, int],
) -> None:
    core = mam.mamba2
    tokens = frames * joints

    # The temporal branch runs the same parameterized Mamba2 core twice when
    # bidirectional=True. Parameter count is unchanged, execution MACs double.
    executions = 2 if (
        getattr(mam, "mode", "") == "temporal"
        and getattr(mam, "temporal_bidirectional", False)
    ) else 1

    in_proj = getattr(core, "in_proj", None)
    out_proj = getattr(core, "out_proj", None)
    conv1d = getattr(core, "conv1d", None)
    if in_proj is None or out_proj is None or conv1d is None:
        raise AttributeError(
            "Unsupported Mamba2 implementation: expected in_proj, conv1d and out_proj"
        )

    projection_and_conv = tokens * (
        _weight_numel(in_proj)
        + _weight_numel(conv1d)
        + _weight_numel(out_proj)
    )

    # MSM reuses the current-frame dt rows in in_proj and adds only a
    # previous-frame projection. T=1 executes an empty previous-frame matmul.
    previous_weight = getattr(in_proj, "previous_weight", None)
    if previous_weight is not None:
        _add(categories, mamba_msm_dt=executions * joints * max(frames - 1, 0)
             * int(previous_weight.numel()))

    d_inner = int(
        getattr(core, "d_inner", getattr(out_proj, "in_features", 0))
    )
    d_state = int(getattr(core, "d_state", 0))
    if d_inner <= 0 or d_state <= 0:
        raise AttributeError(
            "Cannot infer Mamba2 d_inner/d_state for analytical SSD counting"
        )

    # Equivalent recurrent form:
    #   state update B*x: d_inner*d_state MACs/token
    #   state readout C*h: d_inner*d_state MACs/token
    ssd = 2 * tokens * d_inner * d_state

    _add(
        categories,
        mamba_projection_conv=executions * projection_and_conv,
        mamba_ssd=executions * ssd,
    )

    mode = str(getattr(mam, "mode", ""))
    if mode == "spatial":
        _profile_dynamic_spatial_gcn(mam, frames, joints, categories)
    elif mode == "temporal":
        _profile_dynamic_temporal_gcn(mam, frames, joints, categories)
    else:
        raise ValueError(f"Unsupported MAM mode: {mode!r}")


def _profile_mlp(
    mlp: Any,
    frames: int,
    joints: int,
    categories: MutableMapping[str, int],
) -> None:
    if mlp is None or mlp.__class__.__name__ == "Identity":
        return
    tokens = frames * joints
    fc1 = getattr(mlp, "fc1", None)
    fc2 = getattr(mlp, "fc2", None)
    if fc1 is None or fc2 is None:
        raise AttributeError("Unsupported MLP: expected fc1 and fc2")
    _add(categories, mlp=_linear_macs(fc1, tokens) + _linear_macs(fc2, tokens))


def _profile_agformer_block(
    block: Any,
    frames: int,
    joints: int,
    categories: MutableMapping[str, int],
) -> None:
    mixer = block.mixer
    name = mixer.__class__.__name__
    if name == "Attention":
        _profile_attention(mixer, frames, joints, categories)
    elif name == "MAM":
        _profile_mamba2_core(mixer, frames, joints, categories)
    else:
        raise NotImplementedError(
            f"MAC formula is not implemented for mixer {name!r}"
        )
    _profile_mlp(getattr(block, "mlp", None), frames, joints, categories)


def _profile_input_gcn(
    gcn: Any,
    frames: int,
    joints: int,
    mode: str,
    categories: MutableMapping[str, int],
) -> None:
    tokens = frames * joints
    dim = int(gcn.dim)

    # h0=x@W[0], h1=x@W[1].
    projections = 2 * tokens * dim * dim
    if mode == "spatial":
        # The code executes two dense adjacency matmuls, even though one input
        # is diagonal-masked and the other is off-diagonal-masked.
        graph_mix = 2 * frames * joints * joints * dim
    elif mode == "temporal":
        # Dense similarity x@x^T plus two dense adjacency matmuls.
        graph_mix = 3 * joints * frames * frames * dim
    else:
        raise ValueError(mode)
    _add(categories, input_gcn=projections + graph_mix)


def _profile_head(
    model: Any,
    frames: int,
    joints: int,
    categories: MutableMapping[str, int],
) -> None:
    tokens = frames * joints
    total = 0
    rep_logit = getattr(model, "rep_logit", None)
    if rep_logit is not None:
        for module in rep_logit.modules():
            if module.__class__.__name__ in {"Linear", "Conv1d", "Conv2d"}:
                total += _linear_macs(module, tokens)
    head = getattr(model, "head", None)
    if head is not None and head.__class__.__name__ != "Identity":
        total += _linear_macs(head, tokens)
    _add(categories, regression_head=total)


def profile_model(model: Any, frames: int, joints: int) -> Dict[str, Any]:
    categories: MutableMapping[str, int] = defaultdict(int)
    tokens = frames * joints

    # Input projection.
    categories["input_embedding"] += _linear_macs(model.joints_embed, tokens)

    # The branch currently applies both GCNs before the three-stage backbone.
    _profile_input_gcn(model.gcn_s, frames, joints, "spatial", categories)
    _profile_input_gcn(model.gcn_t, frames, joints, "temporal", categories)

    layer_reports: List[LayerReport] = []
    for index, layer in enumerate(model.layers):
        if getattr(layer, "hierarchical", False):
            raise NotImplementedError(
                "The current analytical counter supports hierarchical=False only"
            )

        layer_categories: MutableMapping[str, int] = defaultdict(int)
        _profile_agformer_block(layer.spatial, frames, joints, layer_categories)
        _profile_agformer_block(layer.temporal, frames, joints, layer_categories)
        for key, value in layer_categories.items():
            categories[key] += value

        ssd_macs = int(layer_categories.get("mamba_ssd", 0))
        conventional = sum(layer_categories.values()) - ssd_macs
        layer_reports.append(
            LayerReport(
                index=index,
                spatial_mixer=_mixer_name(layer.spatial.mixer),
                temporal_mixer=_mixer_name(layer.temporal.mixer),
                parameters=_module_parameters(layer),
                conventional_macs=conventional,
                ssd_macs=ssd_macs,
            )
        )

    _profile_head(model, frames, joints, categories)

    ssd_macs = int(categories.get("mamba_ssd", 0))
    conventional_macs = sum(categories.values()) - ssd_macs
    strict_macs = conventional_macs + ssd_macs

    parameter_groups = {
        "input_embedding": _module_parameters(model.joints_embed)
        + int(model.pos_embed.numel()),
        "input_gcn": _module_parameters(model.gcn_s)
        + _module_parameters(model.gcn_t),
        "backbone": _module_parameters(model.layers),
        "regression_head": _module_parameters(model.norm)
        + _module_parameters(model.rep_logit)
        + _module_parameters(model.head),
    }

    total_parameters = sum(
        int(p.numel()) for p in model.parameters() if p.requires_grad
    )
    grouped_parameters = sum(parameter_groups.values())
    if grouped_parameters != total_parameters:
        parameter_groups["other"] = total_parameters - grouped_parameters

    return {
        "input": {
            "batch_size": 1,
            "frames": frames,
            "joints": joints,
            "tokens": tokens,
        },
        "parameters": {
            "total": total_parameters,
            "groups": parameter_groups,
        },
        "macs": {
            "conventional": conventional_macs,
            "ssd_recurrence": ssd_macs,
            "strict": strict_macs,
            "per_output_frame_conventional": conventional_macs / frames,
            "per_output_frame_strict": strict_macs / frames,
            "categories": dict(sorted(categories.items())),
        },
        "layers": [
            {**asdict(layer), "strict_macs": layer.strict_macs}
            for layer in layer_reports
        ],
        "conventions": {
            "one_mac": "one multiply-accumulate",
            "flops_conversion": "approximately 2 FLOPs per MAC",
            "excluded": [
                "bias additions",
                "normalization",
                "activations",
                "softmax",
                "top-k selection",
                "elementwise gates/residuals",
                "exp/cumsum and data movement",
            ],
            "strict_ssd_formula": "2 * T * J * d_inner * d_state per Mamba2 execution",
        },
    }


def _format_count(value: float, unit: float, suffix: str) -> str:
    return f"{value / unit:,.3f} {suffix}"


def _print_report(report: Mapping[str, Any], config_path: Path) -> None:
    input_info = report["input"]
    params = report["parameters"]
    macs = report["macs"]

    print(f"Config: {config_path}")
    print(
        "Input: batch=1, "
        f"T={input_info['frames']}, J={input_info['joints']}, "
        f"tokens={input_info['tokens']}"
    )
    print()
    print(f"Trainable parameters: {_format_count(params['total'], MEGA, 'M')}")
    for name, value in params["groups"].items():
        print(f"  {name:24s} {_format_count(value, MEGA, 'M')}")

    print()
    print("MAC totals (batch=1):")
    print(
        f"  conventional            {_format_count(macs['conventional'], GIGA, 'G MACs')}"
    )
    print(
        f"  + SSD recurrence        {_format_count(macs['ssd_recurrence'], GIGA, 'G MACs')}"
    )
    print(
        f"  strict                  {_format_count(macs['strict'], GIGA, 'G MACs')}"
    )
    print(
        f"  strict FLOPs (~2x)      {_format_count(2 * macs['strict'], GIGA, 'G FLOPs')}"
    )
    print(
        "  per output frame        "
        f"{_format_count(macs['per_output_frame_strict'], MEGA, 'M MACs/frame')}"
    )

    print()
    print("MAC breakdown:")
    for name, value in macs["categories"].items():
        print(f"  {name:24s} {_format_count(value, GIGA, 'G')}")

    print()
    print("Backbone layers:")
    print(
        "  idx  spatial mixer                 temporal mixer                "
        " params(M)  conventional(G)  SSD(G)  strict(G)"
    )
    for layer in report["layers"]:
        print(
            f"  {layer['index']:>3d}  "
            f"{layer['spatial_mixer']:<29.29s} "
            f"{layer['temporal_mixer']:<29.29s} "
            f"{layer['parameters'] / MEGA:>9.3f} "
            f"{layer['conventional_macs'] / GIGA:>16.3f} "
            f"{layer['ssd_macs'] / GIGA:>7.3f} "
            f"{layer['strict_macs'] / GIGA:>9.3f}"
        )

    print()
    print("Notes:")
    print("  - MACs are for one complete input clip, not one training batch.")
    print("  - Temporal bidirectional Mamba2 is counted twice but parameters once.")
    print("  - DynamicTemporalGCN is counted as dense O(T^2), matching the code.")
    print("  - Use the same convention when comparing against a paper value.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analytical parameter/MAC counter for the mamba2 branch"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="YAML config used to instantiate MotionAGFormer",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Override config n_frames for the MAC calculation",
    )
    parser.add_argument(
        "--joints",
        type=int,
        default=None,
        help="Override config num_joints for the MAC calculation",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path for a JSON copy of the report",
    )
    return parser.parse_args()


def main() -> None:
    cli = _parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    config_path = Path(cli.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    # Import project/Torch dependencies only after parsing arguments. This also
    # lets standard-library tools such as py_compile validate the script on a
    # machine without the training environment installed.
    from utils.learning import load_model
    from utils.tools import get_config

    config = get_config(str(config_path))
    frames = int(cli.frames if cli.frames is not None else config.n_frames)
    joints = int(cli.joints if cli.joints is not None else config.num_joints)

    model = load_model(config)
    model.eval()
    report = profile_model(model, frames=frames, joints=joints)
    _print_report(report, config_path)

    if cli.json is not None:
        output_path = cli.json
        if not output_path.is_absolute():
            output_path = repo_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nJSON report: {output_path}")


if __name__ == "__main__":
    main()


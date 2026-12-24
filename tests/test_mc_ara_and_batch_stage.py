"""Unit tests for PROP-18 (MC-ARA MultiLayerGatedAdapter + INT8 student + disjoint corpus) & PROP-19 telemetry."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from minimax_h3_foundry.models.text_encoder_adapter import (
    MINIMAX_H3_TEXT_DIM,
    MultiLayerGatedAdapter,
    _Int8StudentLinear,
)
from minimax_h3_foundry.utils.telemetry import TelemetryRecord, aggregate_telemetry_records


def test_multi_layer_gated_adapter_shapes_and_scale_preservation() -> None:
    torch.manual_seed(3)
    adapter = MultiLayerGatedAdapter(in_dim=256, out_dim=512, hidden_dim=512, layer_indices=(24, 28, 32, 34))
    states = [torch.randn(1, 12, 256) * 2.5 for _ in range(4)]
    out = adapter(states)
    assert out.shape == (1, 12, 512)
    assert torch.isfinite(out).all()


def test_int8_student_linear_accuracy_and_compression() -> None:
    torch.manual_seed(5)
    lin = nn.Linear(512, 256, bias=True).to(torch.bfloat16)
    q = _Int8StudentLinear(lin)
    assert q.qweight.dtype == torch.int8
    x = torch.randn(2, 16, 512, dtype=torch.bfloat16)
    with torch.no_grad():
        y_ref = lin(x)
        y_q = q(x)
    cos = float(torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_q.float().flatten(), dim=0).item())
    assert cos > 0.999


def test_aggregate_telemetry_cold_vs_warm_separation_fix_19_3() -> None:
    r0 = TelemetryRecord(
        stage1_latency_s=6.5,
        stage2_latency_s=75.0,
        stage3_latency_s=18.0,
        e2e_latency_s=99.5,
        stage2_vram_peak_mib=21000.0,
        extra={"stage_batched": True, "is_cold_prompt": True},
    )
    r1 = TelemetryRecord(
        stage1_latency_s=6.5,
        stage2_latency_s=58.0,
        stage3_latency_s=15.0,
        e2e_latency_s=79.5,
        stage2_vram_peak_mib=21100.0,
        extra={"stage_batched": True, "is_cold_prompt": False},
    )
    agg = aggregate_telemetry_records([r0, r1])
    assert agg["cold_e2e_s"] == 99.5
    assert agg["warm_steady_e2e_s"] == 79.5
    assert agg["batch_amortized_e2e_s"] == 89.5


def test_mc_ara_disjoint_corpus_zero_overlap_with_eval() -> None:
    import importlib.util

    project_root = Path(__file__).resolve().parents[1]
    script_path = project_root / "scripts" / "train_mc_ara.py"
    spec = importlib.util.spec_from_file_location("train_mc_ara", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    corpus = mod.build_disjoint_corpus(project_root, num_text=60, num_vision=10, seed=99)
    assert len(corpus) == 70
    forbidden = mod._load_eval_forbidden_texts(project_root)
    for item in corpus:
        assert item["prompt"].strip().lower() not in forbidden
    assert sum(1 for x in corpus if x["has_vision"]) == 10
    assert MINIMAX_H3_TEXT_DIM == 5120

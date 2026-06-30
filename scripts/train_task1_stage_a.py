#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


MODALITY_ALIASES = {
    "pose": "kinematics",
    "spatial": "trajectory",
}

CANONICAL_MODALITIES = ("audio", "kinematics", "trajectory")


def _normalize_modality_name(name: str) -> str:
    raw = str(name).strip().lower()
    return MODALITY_ALIASES.get(raw, raw)


def _load_feature_array(data: np.lib.npyio.NpzFile, canonical_key: str) -> np.ndarray:
    key = _normalize_modality_name(canonical_key)
    legacy_key = None
    if key == "kinematics":
        legacy_key = "pose"
    elif key == "trajectory":
        legacy_key = "spatial"

    if key in data:
        return data[key].astype(np.float32)
    if legacy_key is not None and legacy_key in data:
        return data[legacy_key].astype(np.float32)
    tried = [key] + ([legacy_key] if legacy_key is not None else [])
    raise KeyError(f"feature key not found in npz. tried={tried}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train Task1 Stage-A baseline: Audio/Kinematics/Trajectory -> concat -> temporal transformer -> "
            "attention pooling -> highlight_label classification."
        )
    )
    p.add_argument("--cache-manifest", default="cache/task1_v2_v1/manifest.csv")
    p.add_argument("--output-dir", default="runs/task1_stage_a")
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--device", default="auto", help="auto/cuda/cuda:0/cpu")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--ff-dim", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-classes", type=int, default=3, help="Number of target classes. 3=multiclass, 2=binary.")
    p.add_argument(
        "--target-mode",
        choices=["multiclass", "ordinal"],
        default="multiclass",
        help="multiclass=CrossEntropy over C classes; ordinal=cumulative BCE over C-1 thresholds.",
    )
    p.add_argument(
        "--ordinal-threshold-mode",
        choices=["fixed", "val_macro_f1", "val_class1_f1"],
        default="fixed",
        help=(
            "Only used when target-mode=ordinal. "
            "fixed uses 0.5 for each threshold; "
            "val_* modes grid-search thresholds on val split."
        ),
    )
    p.add_argument("--ordinal-threshold-step", type=float, default=0.02)
    p.add_argument("--ordinal-threshold-min", type=float, default=0.2)
    p.add_argument("--ordinal-threshold-max", type=float, default=0.8)
    p.add_argument(
        "--label-column",
        default="highlight_label",
        help=(
            "Target label source from manifest row. "
            "If manifest has non-empty 'target_label', it takes priority."
        ),
    )
    p.add_argument(
        "--fusion-mode",
        choices=["concat", "pose_guided", "kinematics_guided", "late_fusion", "cross_attn", "gmu"],
        default="concat",
        help=(
            "concat=early fusion baseline; kinematics_guided=kinematics-guided gating; "
            "late_fusion=per-modality heads then logit fusion; "
            "cross_attn=kinematics query attends audio/trajectory; "
            "gmu=Gated Multimodal Unit style fusion."
        ),
    )
    p.add_argument(
        "--model-arch",
        choices=["transformer", "lstm", "tsn", "slowfast"],
        default="transformer",
        help=(
            "Temporal backbone for rally sequence modeling. "
            "transformer=default; lstm=simple LSTM baseline; "
            "tsn=segment-consensus baseline; slowfast=dual-rate baseline."
        ),
    )
    p.add_argument("--tsn-segments", type=int, default=3, help="Number of temporal segments for TSN baseline.")
    p.add_argument(
        "--slowfast-alpha",
        type=int,
        default=4,
        help="Temporal stride for slow pathway in SlowFast baseline.",
    )
    p.add_argument(
        "--modalities",
        default="audio,kinematics,trajectory",
        help=(
            "Comma-separated active modalities from {audio,kinematics,trajectory}. "
            "Legacy aliases {pose,spatial} are still accepted."
        ),
    )
    p.add_argument(
        "--modality-dropout-prob",
        type=float,
        default=0.0,
        help=(
            "Drop probability for modality-dropout baseline. "
            "Applied during training only; keeps at least one modality per sample."
        ),
    )
    p.add_argument(
        "--ball-quality-gate",
        choices=["none", "ratio", "learned_no_quality", "shuffled", "hard_filter"],
        default="none",
        help=(
            "Quality-aware gate for trajectory(Ball) branch. "
            "none=disabled; ratio=scale by quality ratio; "
            "learned_no_quality=learned gate without explicit quality ratio; "
            "shuffled=ratio gate with shuffled quality (sanity baseline); "
            "hard_filter=drop low-quality ball branch."
        ),
    )
    p.add_argument(
        "--ball-gate-source",
        choices=["visible", "missing"],
        default="visible",
        help="Quality source for ball gate. visible uses ball_visible_ratio; missing uses (1-ball_missing_ratio).",
    )
    p.add_argument(
        "--ball-gate-min",
        type=float,
        default=0.2,
        help="Minimum gate weight when ball quality is low (used when --ball-quality-gate=ratio).",
    )
    p.add_argument(
        "--ball-hard-thr",
        type=float,
        default=0.5,
        help="Threshold for --ball-quality-gate hard_filter (quality<thr => zero trajectory branch).",
    )
    p.add_argument(
        "--ball-visible-index",
        type=int,
        default=0,
        help="Trajectory feature index interpreted as ball-visible proxy.",
    )
    p.add_argument(
        "--ball-missing-index",
        type=int,
        default=1,
        help="Trajectory feature index interpreted as ball-missing proxy.",
    )
    p.add_argument("--class-weight-mode", choices=["none", "balanced"], default="balanced")
    p.add_argument(
        "--aux-loss-mode",
        choices=["none", "constant", "schedule"],
        default="none",
        help="none=Stage-A main head only; others enable termination/intensity auxiliary heads.",
    )
    p.add_argument("--aux-lambda-term", type=float, default=0.1)
    p.add_argument("--aux-lambda-intensity", type=float, default=0.1)
    p.add_argument("--save-last", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume-ckpt", default="", help="Optional checkpoint path for eval-only or resume.")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--no-normalize", action="store_false", dest="normalize")
    p.set_defaults(normalize=True)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    raw = str(name).strip().lower()
    if raw == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if raw.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(raw)


def normalize_fusion_mode(raw: str) -> str:
    mode = str(raw).strip().lower()
    if mode == "kinematics_guided":
        return "pose_guided"
    return mode


def parse_modalities(raw: str) -> Dict[str, bool]:
    allowed = set(CANONICAL_MODALITIES)
    items = [_normalize_modality_name(x) for x in str(raw).split(",") if str(x).strip()]
    if not items:
        raise ValueError("--modalities cannot be empty")
    bad = [x for x in items if x not in allowed]
    if bad:
        raise ValueError(f"invalid modalities: {bad}; allowed={sorted(allowed)}")
    active = set(items)
    out = {k: (k in active) for k in CANONICAL_MODALITIES}
    if not any(out.values()):
        raise ValueError("at least one modality must be active")
    return out


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Task1CacheDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        rows: List[Dict[str, str]],
        norm_stats: Optional[Dict[str, np.ndarray]] = None,
        ball_visible_index: int = 0,
        ball_missing_index: int = 1,
    ) -> None:
        self.rows = rows
        self.norm_stats = norm_stats
        self.ball_visible_index = int(ball_visible_index)
        self.ball_missing_index = int(ball_missing_index)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        npz_path = Path(row["npz_path"])
        data = np.load(npz_path, allow_pickle=True)

        audio = _load_feature_array(data, "audio")   # [T, Da]
        kinematics = _load_feature_array(data, "kinematics")   # [T, Dk]
        trajectory = _load_feature_array(data, "trajectory")   # [T, Dt]
        mask = data["mask"].astype(np.float32)     # [T]
        delta_t = data["delta_t"].astype(np.float32)  # [T]

        # Raw (pre-normalization) ball quality proxies for quality-aware gating.
        t_len = int(trajectory.shape[0])
        ds = int(trajectory.shape[1]) if trajectory.ndim == 2 else 0
        ball_visible = np.zeros((t_len,), dtype=np.float32)
        ball_missing = np.ones((t_len,), dtype=np.float32)
        if ds > 0 and 0 <= self.ball_visible_index < ds:
            ball_visible = np.clip(trajectory[:, self.ball_visible_index], 0.0, 1.0).astype(np.float32)
        if ds > 0 and 0 <= self.ball_missing_index < ds:
            ball_missing = np.clip(trajectory[:, self.ball_missing_index], 0.0, 1.0).astype(np.float32)
        else:
            ball_missing = (1.0 - ball_visible).astype(np.float32)

        if self.norm_stats is not None:
            audio = (audio - self.norm_stats["audio_mean"]) / self.norm_stats["audio_std"]
            kinematics = (kinematics - self.norm_stats["kinematics_mean"]) / self.norm_stats["kinematics_std"]
            trajectory = (trajectory - self.norm_stats["trajectory_mean"]) / self.norm_stats["trajectory_std"]

        # Allow manifest-level target override (used by relabel / sanity checks).
        target_label = resolve_row_target_label(row)

        out = {
            "audio": torch.from_numpy(audio),
            "kinematics": torch.from_numpy(kinematics),
            "trajectory": torch.from_numpy(trajectory),
            "mask": torch.from_numpy(mask),
            "delta_t": torch.from_numpy(delta_t).unsqueeze(-1),  # [T,1]
            "ball_visible": torch.from_numpy(ball_visible),
            "ball_missing": torch.from_numpy(ball_missing),
            "label_highlight": torch.tensor(target_label, dtype=torch.long),
            "label_termination": torch.tensor(int(data["label_termination"]), dtype=torch.long),
            "label_intensity": torch.tensor(int(data["label_intensity"]), dtype=torch.long),
        }
        return out


def split_rows(rows: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    train = [r for r in rows if str(r.get("split", "")).strip().lower() == "train"]
    val = [r for r in rows if str(r.get("split", "")).strip().lower() == "val"]
    test = [r for r in rows if str(r.get("split", "")).strip().lower() == "test"]
    return train, val, test


def resolve_row_target_label(row: Dict[str, str]) -> int:
    target_label_raw = str(row.get("target_label", "")).strip()
    if target_label_raw != "":
        return int(target_label_raw)

    label_col = str(row.get("_label_column", "highlight_label")).strip()
    if label_col and label_col in row and str(row[label_col]).strip() != "":
        return int(row[label_col])

    if "highlight_label" in row and str(row["highlight_label"]).strip() != "":
        return int(row["highlight_label"])

    raise KeyError("unable to resolve target label from row")


def compute_norm_stats(rows: List[Dict[str, str]]) -> Dict[str, np.ndarray]:
    def _accumulate(keys: Iterable[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sum_v = None
        sq_v = None
        cnt_v = None
        for row in rows:
            d = np.load(Path(row["npz_path"]), allow_pickle=True)
            mask = d["mask"].astype(np.float32) > 0.5
            for key in keys:
                arr = _load_feature_array(d, key)
                if arr.ndim != 2:
                    raise ValueError(f"expected 2D feature for key={key}, got shape={arr.shape}")
                valid = arr[mask]
                if valid.size == 0:
                    continue
                if sum_v is None:
                    sum_v = np.zeros(valid.shape[1], dtype=np.float64)
                    sq_v = np.zeros(valid.shape[1], dtype=np.float64)
                    cnt_v = np.zeros(valid.shape[1], dtype=np.float64)
                sum_v += valid.sum(axis=0, dtype=np.float64)
                sq_v += np.square(valid, dtype=np.float64).sum(axis=0, dtype=np.float64)
                cnt_v += valid.shape[0]
        if sum_v is None:
            raise RuntimeError("no valid feature rows for normalization")
        return sum_v, sq_v, cnt_v

    stats: Dict[str, np.ndarray] = {}
    for key in CANONICAL_MODALITIES:
        sum_v, sq_v, cnt_v = _accumulate([key])
        mean = (sum_v / np.maximum(cnt_v, 1.0)).astype(np.float32)
        var = (sq_v / np.maximum(cnt_v, 1.0) - np.square(mean, dtype=np.float32)).astype(np.float32)
        std = np.sqrt(np.maximum(var, 1e-6), dtype=np.float32)
        stats[f"{key}_mean"] = mean
        stats[f"{key}_std"] = std
    return stats


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Task1StageAModel(nn.Module):
    def __init__(
        self,
        audio_dim: int,
        kinematics_dim: int,
        trajectory_dim: int,
        hidden_dim: int = 128,
        ff_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_len: int = 96,
        fusion_mode: str = "concat",
        model_arch: str = "transformer",
        num_classes: int = 3,
        target_mode: str = "multiclass",
        tsn_segments: int = 3,
        slowfast_alpha: int = 4,
        modality_dropout_prob: float = 0.0,
        ball_quality_gate: str = "none",
        ball_gate_min: float = 0.2,
    ) -> None:
        super().__init__()
        self.fusion_mode = normalize_fusion_mode(fusion_mode)
        if self.fusion_mode not in {"concat", "pose_guided", "late_fusion", "cross_attn", "gmu"}:
            raise ValueError(f"unsupported fusion_mode={fusion_mode}")
        self.model_arch = str(model_arch).strip().lower()
        if self.model_arch not in {"transformer", "lstm", "tsn", "slowfast"}:
            raise ValueError(f"unsupported model_arch={model_arch}")
        self.target_mode = str(target_mode).strip().lower()
        if self.target_mode not in {"multiclass", "ordinal"}:
            raise ValueError(f"unsupported target_mode={target_mode}")
        self.tsn_segments = int(max(2, tsn_segments))
        self.slowfast_alpha = int(max(2, slowfast_alpha))
        self.modality_dropout_prob = float(max(0.0, min(0.95, modality_dropout_prob)))
        self.ball_gate_min = float(max(0.0, min(1.0, ball_gate_min)))
        self.ball_quality_gate_mode = str(ball_quality_gate).strip().lower()
        self.learned_no_quality_gate = self.ball_quality_gate_mode == "learned_no_quality"

        self.audio_enc = MLPEncoder(audio_dim, hidden_dim, dropout=dropout)
        # Keep legacy module names for checkpoint compatibility.
        self.pose_enc = MLPEncoder(kinematics_dim, hidden_dim, dropout=dropout)
        self.spatial_enc = MLPEncoder(trajectory_dim, hidden_dim, dropout=dropout)
        self.delta_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.learned_no_quality_gate:
            self.learned_ball_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2 + 1, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )

        if self.fusion_mode == "concat":
            self.fusion_proj = nn.Sequential(
                nn.Linear(hidden_dim * 3 + 1, hidden_dim),  # + delta_t
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.fusion_mode == "pose_guided":
            # g_a(t)=sigmoid(W_a[H_p;H_a]), g_s(t)=sigmoid(W_s[H_p;H_s])
            self.gate_audio = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.gate_spatial = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        elif self.fusion_mode == "cross_attn":
            self.cross_attn_pa = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=max(1, int(num_heads)),
                dropout=dropout,
                batch_first=True,
            )
            self.cross_attn_ps = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=max(1, int(num_heads)),
                dropout=dropout,
                batch_first=True,
            )
            self.cross_attn_out = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.fusion_mode == "gmu":
            self.gmu_gate = nn.Linear(hidden_dim * 3, 3)
        # Temporal backbone heads
        if self.model_arch == "transformer":
            self.pos_emb = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
            nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.attn_score = nn.Linear(hidden_dim, 1)
        elif self.model_arch == "lstm":
            self.lstm = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=max(1, int(num_layers)),
                batch_first=True,
                dropout=(float(dropout) if int(num_layers) > 1 else 0.0),
                bidirectional=False,
            )
            self.attn_score = nn.Linear(hidden_dim, 1)
        elif self.model_arch == "tsn":
            self.tsn_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:  # slowfast
            self.fast_conv = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )
            self.slow_conv = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )
            self.slowfast_fuse = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        def _make_head(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, out_dim),
            )

        highlight_out_dim = int(num_classes if self.target_mode == "multiclass" else max(1, num_classes - 1))
        if self.fusion_mode == "late_fusion":
            self.head_highlight_audio = _make_head(highlight_out_dim)
            self.head_highlight_pose = _make_head(highlight_out_dim)
            self.head_highlight_spatial = _make_head(highlight_out_dim)
        else:
            self.head_highlight = _make_head(highlight_out_dim)
        self.head_termination = _make_head(5)
        self.head_intensity = _make_head(5)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x:[B,T,H], mask:[B,T]
        m = mask.to(dtype=x.dtype).unsqueeze(-1)
        den = torch.clamp(m.sum(dim=1), min=1.0)
        return (x * m).sum(dim=1) / den

    def _apply_modality_dropout(
        self,
        ha: torch.Tensor,
        hk: torch.Tensor,
        ht: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (not self.training) or self.modality_dropout_prob <= 0.0:
            return ha, hk, ht
        b = int(ha.size(0))
        keep_prob = float(max(1e-6, 1.0 - self.modality_dropout_prob))
        keep = (torch.rand((b, 3), device=ha.device) < keep_prob).to(dtype=ha.dtype)
        zero_rows = torch.sum(keep, dim=1) < 0.5
        if torch.any(zero_rows):
            z_idx = torch.where(zero_rows)[0]
            pick = torch.randint(low=0, high=3, size=(int(z_idx.numel()),), device=ha.device)
            keep[z_idx] = 0.0
            keep[z_idx, pick] = 1.0
        keep = keep / keep_prob
        return (
            ha * keep[:, 0].view(b, 1, 1),
            hk * keep[:, 1].view(b, 1, 1),
            ht * keep[:, 2].view(b, 1, 1),
        )

    def _tsn_pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Segmental consensus pooling (TSN-style average consensus).
        b, t, h = x.shape
        k = int(self.tsn_segments)
        # [B,T] in [0..K-1]
        idx = torch.arange(t, device=x.device, dtype=torch.long).view(1, t).expand(b, t)
        seg_id = torch.clamp((idx * k) // max(t, 1), min=0, max=k - 1)
        seg_feats: List[torch.Tensor] = []
        for s in range(k):
            ms = (seg_id == s).to(dtype=x.dtype) * mask.to(dtype=x.dtype)
            den = torch.clamp(ms.sum(dim=1, keepdim=True), min=1.0)
            fs = (x * ms.unsqueeze(-1)).sum(dim=1) / den
            seg_feats.append(fs)
        seg = torch.stack(seg_feats, dim=1)  # [B,K,H]
        seg = self.tsn_proj(seg)
        return seg.mean(dim=1)

    def _slowfast_pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x:[B,T,H], mask:[B,T]
        b, t, h = x.shape
        xf = x.transpose(1, 2)  # [B,H,T]
        hf = self.fast_conv(xf).transpose(1, 2)  # [B,T,H]
        pf = self._masked_mean(hf, mask)

        idx = torch.arange(0, t, step=int(self.slowfast_alpha), device=x.device, dtype=torch.long)
        if idx.numel() == 0 or int(idx[-1].item()) != t - 1:
            idx = torch.cat([idx, torch.tensor([t - 1], device=x.device, dtype=torch.long)], dim=0)
            idx = torch.unique(idx, sorted=True)
        xs = x.index_select(dim=1, index=idx).transpose(1, 2)  # [B,H,Ts]
        ms = mask.index_select(dim=1, index=idx)  # [B,Ts]
        hs = self.slow_conv(xs).transpose(1, 2)  # [B,Ts,H]
        ps = self._masked_mean(hs, ms)

        return self.slowfast_fuse(torch.cat([pf, ps], dim=-1))

    def _temporal_pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        key_padding_mask = mask < 0.5
        if self.model_arch == "transformer":
            t = x.size(1)
            x = x + self.pos_emb[:, :t, :]
            h = self.transformer(x, src_key_padding_mask=key_padding_mask)
            attn_logits = self.attn_score(h).squeeze(-1)  # [B,T]
            attn_logits = attn_logits.masked_fill(key_padding_mask, -1e9)
            attn = F.softmax(attn_logits, dim=-1)
            return torch.sum(h * attn.unsqueeze(-1), dim=1)
        if self.model_arch == "lstm":
            h, _ = self.lstm(x)
            attn_logits = self.attn_score(h).squeeze(-1)
            attn_logits = attn_logits.masked_fill(key_padding_mask, -1e9)
            attn = F.softmax(attn_logits, dim=-1)
            return torch.sum(h * attn.unsqueeze(-1), dim=1)
        if self.model_arch == "tsn":
            return self._tsn_pool(x, mask)
        return self._slowfast_pool(x, mask)

    def _fuse_main(
        self,
        ha: torch.Tensor,
        hk: torch.Tensor,
        ht: torch.Tensor,
        delta_t: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.fusion_mode == "concat":
            x = torch.cat([ha, hk, ht, delta_t], dim=-1)
            return self.fusion_proj(x)

        delta_emb = self.delta_proj(delta_t)
        if self.fusion_mode == "pose_guided":
            ga = torch.sigmoid(self.gate_audio(torch.cat([hk, ha], dim=-1)))
            gs = torch.sigmoid(self.gate_spatial(torch.cat([hk, ht], dim=-1)))
            return hk + ga * ha + gs * ht + delta_emb
        if self.fusion_mode == "cross_attn":
            key_padding_mask = mask < 0.5
            ca, _ = self.cross_attn_pa(
                query=hk,
                key=ha,
                value=ha,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            cs, _ = self.cross_attn_ps(
                query=hk,
                key=ht,
                value=ht,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            return self.cross_attn_out(torch.cat([hk, ca, cs], dim=-1)) + delta_emb
        if self.fusion_mode == "gmu":
            w = torch.softmax(self.gmu_gate(torch.cat([ha, hk, ht], dim=-1)), dim=-1)
            return w[..., 0:1] * ha + w[..., 1:2] * hk + w[..., 2:3] * ht + delta_emb
        raise ValueError(f"unsupported fusion mode in _fuse_main: {self.fusion_mode}")

    def forward(
        self,
        audio: torch.Tensor,
        kinematics: torch.Tensor,
        trajectory: torch.Tensor,
        delta_t: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # audio/kinematics/trajectory: [B,T,D*], mask: [B,T], delta_t: [B,T,1]
        ha = self.audio_enc(audio)
        hk = self.pose_enc(kinematics)
        ht = self.spatial_enc(trajectory)

        if self.learned_no_quality_gate:
            g = torch.sigmoid(self.learned_ball_gate(torch.cat([ha, hk, delta_t], dim=-1)))
            g = self.ball_gate_min + (1.0 - self.ball_gate_min) * g
            ht = ht * g

        ha, hk, ht = self._apply_modality_dropout(ha, hk, ht)

        if self.fusion_mode == "late_fusion":
            d = self.delta_proj(delta_t)
            pa = self._temporal_pool(ha + d, mask)
            pk = self._temporal_pool(hk + d, mask)
            pt = self._temporal_pool(ht + d, mask)
            pooled = (pa + pk + pt) / 3.0
            logits_highlight = (
                self.head_highlight_audio(pa)
                + self.head_highlight_pose(pk)
                + self.head_highlight_spatial(pt)
            ) / 3.0
        else:
            x = self._fuse_main(ha=ha, hk=hk, ht=ht, delta_t=delta_t, mask=mask)
            pooled = self._temporal_pool(x, mask)
            logits_highlight = self.head_highlight(pooled)

        return {
            "pooled": pooled,
            "logits_highlight": logits_highlight,
            "logits_termination": self.head_termination(pooled),
            "logits_intensity": self.head_intensity(pooled),
        }


@dataclass
class EpochResult:
    loss: float
    acc: float
    macro_f1: float
    weighted_f1: float
    class1_f1: float
    confusion: np.ndarray


def _compute_metrics(y_true: List[int], y_pred: List[int], num_classes: int) -> EpochResult:
    if not y_true:
        z = np.zeros((num_classes, num_classes), dtype=np.int64)
        return EpochResult(loss=0.0, acc=0.0, macro_f1=0.0, weighted_f1=0.0, class1_f1=0.0, confusion=z)
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    per_cls = f1_score(y_true_arr, y_pred_arr, average=None, labels=list(range(num_classes)), zero_division=0)
    c1 = float(per_cls[1] if len(per_cls) > 1 else 0.0)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes)))
    return EpochResult(loss=0.0, acc=acc, macro_f1=macro, weighted_f1=weighted, class1_f1=c1, confusion=cm)


def _compute_loss_weights(rows: List[Dict[str, str]], num_classes: int) -> torch.Tensor:
    counts = np.zeros((num_classes,), dtype=np.float64)
    for r in rows:
        cls = resolve_row_target_label(r)
        if 0 <= cls < num_classes:
            counts[cls] += 1.0
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.from_numpy(weights.astype(np.float32))


def _compute_ordinal_pos_weights(rows: List[Dict[str, str]], num_classes: int) -> torch.Tensor:
    # For threshold k, target is 1 if y > k. pos_weight = neg/pos.
    y = np.asarray([resolve_row_target_label(r) for r in rows], dtype=np.int64)
    out = np.ones((max(1, num_classes - 1),), dtype=np.float32)
    for k in range(num_classes - 1):
        pos = float(np.sum(y > k))
        neg = float(np.sum(y <= k))
        if pos <= 0.0:
            out[k] = 1.0
        else:
            out[k] = max(neg / pos, 1e-3)
    return torch.from_numpy(out.astype(np.float32))


def _ordinal_targets(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    # y: [B] class id in [0..C-1], output: [B,C-1] with entries I(y > k)
    thr = torch.arange(num_classes - 1, device=y.device, dtype=y.dtype).unsqueeze(0)
    return (y.unsqueeze(1) > thr).to(dtype=torch.float32)


def _ordinal_predict(logits: torch.Tensor, thresholds: Optional[torch.Tensor] = None) -> torch.Tensor:
    # Count how many thresholds are passed to get class index.
    p = torch.sigmoid(logits)
    if thresholds is None:
        thr = torch.full((p.size(1),), 0.5, device=p.device, dtype=p.dtype).view(1, -1)
    else:
        thr = thresholds.to(device=p.device, dtype=p.dtype).view(1, -1)
        if int(thr.size(1)) != int(p.size(1)):
            raise ValueError(f"ordinal threshold dim mismatch: got {thr.size(1)} vs logits {p.size(1)}")
    return torch.sum(p > thr, dim=1).to(dtype=torch.long)


def apply_ball_quality_gate(
    trajectory: torch.Tensor,
    mask: torch.Tensor,
    ball_visible: torch.Tensor,
    ball_missing: torch.Tensor,
    gate_mode: str,
    gate_source: str,
    gate_min: float,
    hard_thr: float,
) -> torch.Tensor:
    mode = str(gate_mode).strip().lower()
    if mode in {"none", "learned_no_quality"}:
        return trajectory
    if mode not in {"ratio", "shuffled", "hard_filter"}:
        raise ValueError(f"unsupported ball-quality-gate mode: {gate_mode}")

    m = mask.to(dtype=trajectory.dtype)
    denom = torch.clamp(m.sum(dim=1), min=1.0)

    vis_ratio = (ball_visible.to(dtype=trajectory.dtype) * m).sum(dim=1) / denom
    miss_ratio = (ball_missing.to(dtype=trajectory.dtype) * m).sum(dim=1) / denom

    src = str(gate_source).strip().lower()
    if src == "visible":
        quality = vis_ratio
    elif src == "missing":
        quality = 1.0 - miss_ratio
    else:
        raise ValueError(f"unsupported ball-gate-source: {gate_source}")
    quality = torch.clamp(quality, 0.0, 1.0)
    if mode == "shuffled":
        b = int(quality.numel())
        if b > 1:
            quality = quality[torch.randperm(b, device=quality.device)]
    if mode == "hard_filter":
        thr = float(max(0.0, min(1.0, hard_thr)))
        keep = (quality >= thr).to(dtype=trajectory.dtype)
        return trajectory * keep.view(-1, 1, 1)

    gmin = float(max(0.0, min(1.0, gate_min)))
    gate = gmin + (1.0 - gmin) * quality
    return trajectory * gate.view(-1, 1, 1)


@torch.no_grad()
def collect_highlight_logits(
    model: Task1StageAModel,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    modalities: Dict[str, bool],
    ball_quality_gate: str = "none",
    ball_gate_source: str = "visible",
    ball_gate_min: float = 0.2,
    ball_hard_thr: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_all: List[torch.Tensor] = []
    y_all: List[torch.Tensor] = []
    for batch in loader:
        audio = batch["audio"].to(device, non_blocking=True)
        kinematics = batch["kinematics"].to(device, non_blocking=True)
        trajectory = batch["trajectory"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        delta_t = batch["delta_t"].to(device, non_blocking=True)
        ball_visible = batch["ball_visible"].to(device, non_blocking=True)
        ball_missing = batch["ball_missing"].to(device, non_blocking=True)
        y_h = batch["label_highlight"].to(device, non_blocking=True)

        if not bool(modalities.get("audio", True)):
            audio = torch.zeros_like(audio)
        if not bool(modalities.get("kinematics", True)):
            kinematics = torch.zeros_like(kinematics)
        if not bool(modalities.get("trajectory", True)):
            trajectory = torch.zeros_like(trajectory)
        else:
            trajectory = apply_ball_quality_gate(
                trajectory=trajectory,
                mask=mask,
                ball_visible=ball_visible,
                ball_missing=ball_missing,
                gate_mode=ball_quality_gate,
                gate_source=ball_gate_source,
                gate_min=float(ball_gate_min),
                hard_thr=float(ball_hard_thr),
            )

        out = model(
            audio=audio,
            kinematics=kinematics,
            trajectory=trajectory,
            delta_t=delta_t,
            mask=mask,
        )
        logits_all.append(out["logits_highlight"].detach().cpu())
        y_all.append(y_h.detach().cpu())

    if not logits_all:
        return torch.zeros((0, 0), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
    return torch.cat(logits_all, dim=0), torch.cat(y_all, dim=0)


def tune_ordinal_thresholds(
    val_logits: torch.Tensor,
    val_y: torch.Tensor,
    num_classes: int,
    mode: str,
    thr_min: float,
    thr_max: float,
    thr_step: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    # Currently robustly supported for 3-class (2-threshold) setting.
    c1 = int(num_classes - 1)
    if int(num_classes) != 3 or c1 != 2:
        return (
            torch.full((max(1, c1),), 0.5, dtype=torch.float32),
            {"supported": 0.0, "best_score": 0.0, "val_macro_f1": 0.0, "val_class1_f1": 0.0, "grid_size": 0.0},
        )

    lo = float(max(1e-3, min(0.999, thr_min)))
    hi = float(max(lo, min(0.999, thr_max)))
    step = float(max(1e-3, thr_step))
    values = np.arange(lo, hi + 0.5 * step, step, dtype=np.float64)
    if values.size == 0:
        values = np.asarray([0.5], dtype=np.float64)

    y_true = val_y.detach().cpu().numpy().astype(np.int64)
    best_thr = np.asarray([0.5, 0.5], dtype=np.float64)
    best_score = -1.0
    best_macro = -1.0
    best_c1 = -1.0

    mode_norm = str(mode).strip().lower()
    for t0 in values:
        for t1 in values:
            # Keep thresholds non-decreasing: easier threshold first, stricter later.
            if t0 > t1:
                continue
            thr = torch.tensor([t0, t1], dtype=torch.float32)
            pred = _ordinal_predict(val_logits, thresholds=thr).detach().cpu().numpy().astype(np.int64)
            mm = _compute_metrics(y_true.tolist(), pred.tolist(), num_classes=3)
            score = mm.macro_f1 if mode_norm == "val_macro_f1" else mm.class1_f1
            # tie-break: prefer higher macro then higher class1
            if (score > best_score) or (
                abs(score - best_score) <= 1e-12 and (mm.macro_f1 > best_macro or mm.class1_f1 > best_c1)
            ):
                best_score = float(score)
                best_macro = float(mm.macro_f1)
                best_c1 = float(mm.class1_f1)
                best_thr = np.asarray([t0, t1], dtype=np.float64)

    return (
        torch.from_numpy(best_thr.astype(np.float32)),
        {
            "supported": 1.0,
            "best_score": float(best_score),
            "val_macro_f1": float(best_macro),
            "val_class1_f1": float(best_c1),
            "grid_size": float(values.size),
        },
    )


def _aux_lambdas(mode: str, epoch: int, c_term: float, c_int: float) -> Tuple[float, float]:
    if mode == "none":
        return 0.0, 0.0
    if mode == "constant":
        return float(c_term), float(c_int)
    # schedule: 1-3:0.05, 4-10:0.1, 11+:0.2
    if epoch <= 3:
        return 0.05, 0.05
    if epoch <= 10:
        return 0.1, 0.1
    return 0.2, 0.2


def run_epoch(
    model: Task1StageAModel,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    loss_main_fn: nn.Module,
    ce_term: nn.Module,
    ce_int: nn.Module,
    aux_mode: str,
    target_mode: str,
    epoch_idx: int,
    c_term: float,
    c_int: float,
    grad_clip_norm: float,
    num_classes: int,
    ordinal_thresholds: Optional[torch.Tensor] = None,
    modalities: Optional[Dict[str, bool]] = None,
    ball_quality_gate: str = "none",
    ball_gate_source: str = "visible",
    ball_gate_min: float = 0.2,
    ball_hard_thr: float = 0.5,
) -> EpochResult:
    train_mode = optimizer is not None
    model.train(train_mode)

    y_true: List[int] = []
    y_pred: List[int] = []
    losses: List[float] = []

    lam_t, lam_i = _aux_lambdas(aux_mode, epoch_idx, c_term, c_int)

    for batch in loader:
        audio = batch["audio"].to(device, non_blocking=True)
        kinematics = batch["kinematics"].to(device, non_blocking=True)
        trajectory = batch["trajectory"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        delta_t = batch["delta_t"].to(device, non_blocking=True)
        ball_visible = batch["ball_visible"].to(device, non_blocking=True)
        ball_missing = batch["ball_missing"].to(device, non_blocking=True)

        if modalities is not None:
            if not bool(modalities.get("audio", True)):
                audio = torch.zeros_like(audio)
            if not bool(modalities.get("kinematics", True)):
                kinematics = torch.zeros_like(kinematics)
            if not bool(modalities.get("trajectory", True)):
                trajectory = torch.zeros_like(trajectory)
            else:
                trajectory = apply_ball_quality_gate(
                    trajectory=trajectory,
                    mask=mask,
                    ball_visible=ball_visible,
                    ball_missing=ball_missing,
                    gate_mode=ball_quality_gate,
                    gate_source=ball_gate_source,
                    gate_min=float(ball_gate_min),
                    hard_thr=float(ball_hard_thr),
                )

        y_h = batch["label_highlight"].to(device, non_blocking=True)
        y_t = batch["label_termination"].to(device, non_blocking=True)
        y_i = batch["label_intensity"].to(device, non_blocking=True)

        out = model(
            audio=audio,
            kinematics=kinematics,
            trajectory=trajectory,
            delta_t=delta_t,
            mask=mask,
        )
        logits_h = out["logits_highlight"]
        logits_t = out["logits_termination"]
        logits_i = out["logits_intensity"]

        if str(target_mode) == "ordinal":
            y_ord = _ordinal_targets(y_h, num_classes=int(num_classes))
            loss_main = loss_main_fn(logits_h, y_ord)
        else:
            loss_main = loss_main_fn(logits_h, y_h)
        loss_term = ce_term(logits_t, y_t)
        loss_int = ce_int(logits_i, y_i)
        loss = loss_main + lam_t * loss_term + lam_i * loss_int

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
            optimizer.step()

        if str(target_mode) == "ordinal":
            pred = _ordinal_predict(logits_h, thresholds=ordinal_thresholds)
        else:
            pred = torch.argmax(logits_h, dim=1)
        y_true.extend(y_h.detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())
        losses.append(float(loss.detach().cpu().item()))

    m = _compute_metrics(y_true, y_pred, num_classes=int(num_classes))
    m.loss = float(np.mean(losses)) if losses else 0.0
    return m


def save_confusion_csv(path: Path, cm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + [str(i) for i in range(int(cm.shape[1]))])
        for i in range(cm.shape[0]):
            writer.writerow([str(i)] + [int(x) for x in cm[i].tolist()])


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))

    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = (repo_root / args.cache_manifest).resolve() if not Path(args.cache_manifest).is_absolute() else Path(args.cache_manifest)
    out_dir = (repo_root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise FileNotFoundError(f"cache manifest not found: {manifest_path}")

    if int(args.num_classes) < 2:
        raise ValueError("--num-classes must be >= 2")
    target_mode = str(args.target_mode).strip().lower()
    if str(args.aux_loss_mode) != "none" and (int(args.num_classes) != 3 or target_mode != "multiclass"):
        raise ValueError("aux-loss-mode currently requires --num-classes=3 and --target-mode=multiclass.")
    if float(args.ordinal_threshold_step) <= 0:
        raise ValueError("--ordinal-threshold-step must be > 0")
    if float(args.ordinal_threshold_min) > float(args.ordinal_threshold_max):
        raise ValueError("--ordinal-threshold-min must be <= --ordinal-threshold-max")
    if target_mode != "ordinal" and str(args.ordinal_threshold_mode) != "fixed":
        raise ValueError("--ordinal-threshold-mode val_* requires --target-mode=ordinal")
    modalities = parse_modalities(args.modalities)

    rows = read_manifest(manifest_path)
    if not rows:
        raise RuntimeError(f"empty manifest: {manifest_path}")

    label_col = str(args.label_column).strip()
    for r in rows:
        r["_label_column"] = label_col

    train_rows, val_rows, test_rows = split_rows(rows)
    if not train_rows:
        raise RuntimeError("train split is empty")
    if not val_rows:
        raise RuntimeError("val split is empty")
    if not test_rows:
        raise RuntimeError("test split is empty")

    device = resolve_device(args.device)
    print(f"[Device] {device}")
    print(f"[Rows] train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    print(
        "[Modalities] "
        f"audio={int(bool(modalities['audio']))} "
        f"kinematics={int(bool(modalities['kinematics']))} "
        f"trajectory={int(bool(modalities['trajectory']))}"
    )

    # Infer dimensions from first sample.
    sample0 = np.load(Path(train_rows[0]["npz_path"]), allow_pickle=True)
    audio_dim = int(_load_feature_array(sample0, "audio").shape[1])
    kinematics_dim = int(_load_feature_array(sample0, "kinematics").shape[1])
    trajectory_dim = int(_load_feature_array(sample0, "trajectory").shape[1])
    max_len = int(_load_feature_array(sample0, "audio").shape[0])
    sample0.close()

    norm_stats = None
    if bool(args.normalize):
        print("[Norm] computing train-only normalization stats...")
        ns = compute_norm_stats(train_rows)
        norm_stats = {k: v.astype(np.float32) for k, v in ns.items()}

    train_ds = Task1CacheDataset(
        train_rows,
        norm_stats=norm_stats,
        ball_visible_index=int(args.ball_visible_index),
        ball_missing_index=int(args.ball_missing_index),
    )
    val_ds = Task1CacheDataset(
        val_rows,
        norm_stats=norm_stats,
        ball_visible_index=int(args.ball_visible_index),
        ball_missing_index=int(args.ball_missing_index),
    )
    test_ds = Task1CacheDataset(
        test_rows,
        norm_stats=norm_stats,
        ball_visible_index=int(args.ball_visible_index),
        ball_missing_index=int(args.ball_missing_index),
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    model = Task1StageAModel(
        audio_dim=audio_dim,
        kinematics_dim=kinematics_dim,
        trajectory_dim=trajectory_dim,
        hidden_dim=int(args.hidden_dim),
        ff_dim=int(args.ff_dim),
        num_layers=int(args.num_layers),
        num_heads=int(args.num_heads),
        dropout=float(args.dropout),
        max_len=max_len,
        fusion_mode=str(args.fusion_mode),
        model_arch=str(args.model_arch),
        num_classes=int(args.num_classes),
        target_mode=target_mode,
        tsn_segments=int(args.tsn_segments),
        slowfast_alpha=int(args.slowfast_alpha),
        modality_dropout_prob=float(args.modality_dropout_prob),
        ball_quality_gate=str(args.ball_quality_gate),
        ball_gate_min=float(args.ball_gate_min),
    ).to(device)

    class_weights = None
    ordinal_pos_weights = None
    if args.class_weight_mode == "balanced":
        if target_mode == "multiclass":
            class_weights = _compute_loss_weights(train_rows, num_classes=int(args.num_classes)).to(device)
            print(f"[ClassWeight] {class_weights.detach().cpu().numpy().tolist()}")
        else:
            ordinal_pos_weights = _compute_ordinal_pos_weights(train_rows, num_classes=int(args.num_classes)).to(device)
            print(f"[OrdinalPosWeight] {ordinal_pos_weights.detach().cpu().numpy().tolist()}")

    if target_mode == "multiclass":
        loss_main_fn: nn.Module = nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_main_fn = nn.BCEWithLogitsLoss(pos_weight=ordinal_pos_weights)
    ce_term = nn.CrossEntropyLoss()
    ce_int = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    ckpt_best = out_dir / "best.ckpt"
    ckpt_last = out_dir / "last.ckpt"
    history_csv = out_dir / "history.csv"
    metrics_json = out_dir / "metrics.json"
    config_json = out_dir / "config.json"
    cm_test_csv = out_dir / "confusion_test.csv"
    cm_val_csv = out_dir / "confusion_val_best.csv"

    cfg = {
        "args": vars(args),
        "manifest_path": str(manifest_path),
        "rows": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "dims": {
            "audio": audio_dim,
            "kinematics": kinematics_dim,
            "trajectory": trajectory_dim,
            "max_len": max_len,
        },
        "device": str(device),
        "class_weights": class_weights.detach().cpu().numpy().tolist() if class_weights is not None else None,
        "ordinal_pos_weights": (
            ordinal_pos_weights.detach().cpu().numpy().tolist() if ordinal_pos_weights is not None else None
        ),
        "target_mode": target_mode,
        "modalities": modalities,
        "ordinal_threshold_mode": str(args.ordinal_threshold_mode),
        "normalize": bool(args.normalize),
        "norm_stats": {
            k: v.tolist() for k, v in (norm_stats or {}).items()
        },
    }
    config_json.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.resume_ckpt:
        cp = Path(args.resume_ckpt)
        if not cp.is_absolute():
            cp = (repo_root / cp).resolve()
        if not cp.exists():
            raise FileNotFoundError(f"resume ckpt not found: {cp}")
        payload = torch.load(cp, map_location=device)
        if isinstance(payload, dict) and "model_state" in payload:
            model.load_state_dict(payload["model_state"])
            if (not args.eval_only) and ("optimizer_state" in payload):
                optimizer.load_state_dict(payload["optimizer_state"])
        else:
            model.load_state_dict(payload)
        print(f"[Resume] loaded {cp}")

    history_rows: List[Dict[str, float]] = []
    best_epoch = 0
    best_val_macro = -1.0

    if not args.eval_only:
        for epoch in range(1, int(args.num_epochs) + 1):
            tr = run_epoch(
                model=model,
                loader=train_loader,
                device=device,
                optimizer=optimizer,
                loss_main_fn=loss_main_fn,
                ce_term=ce_term,
                ce_int=ce_int,
                aux_mode=str(args.aux_loss_mode),
                target_mode=target_mode,
                epoch_idx=epoch,
                c_term=float(args.aux_lambda_term),
                c_int=float(args.aux_lambda_intensity),
                grad_clip_norm=float(args.grad_clip_norm),
                num_classes=int(args.num_classes),
                modalities=modalities,
                ball_quality_gate=str(args.ball_quality_gate),
                ball_gate_source=str(args.ball_gate_source),
                ball_gate_min=float(args.ball_gate_min),
                ball_hard_thr=float(args.ball_hard_thr),
            )
            va = run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                optimizer=None,
                loss_main_fn=loss_main_fn,
                ce_term=ce_term,
                ce_int=ce_int,
                aux_mode=str(args.aux_loss_mode),
                target_mode=target_mode,
                epoch_idx=epoch,
                c_term=float(args.aux_lambda_term),
                c_int=float(args.aux_lambda_intensity),
                grad_clip_norm=float(args.grad_clip_norm),
                num_classes=int(args.num_classes),
                modalities=modalities,
                ball_quality_gate=str(args.ball_quality_gate),
                ball_gate_source=str(args.ball_gate_source),
                ball_gate_min=float(args.ball_gate_min),
                ball_hard_thr=float(args.ball_hard_thr),
            )

            history_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": tr.loss,
                    "train_acc": tr.acc,
                    "train_macro_f1": tr.macro_f1,
                    "train_weighted_f1": tr.weighted_f1,
                    "train_class1_f1": tr.class1_f1,
                    "val_loss": va.loss,
                    "val_acc": va.acc,
                    "val_macro_f1": va.macro_f1,
                    "val_weighted_f1": va.weighted_f1,
                    "val_class1_f1": va.class1_f1,
                }
            )

            print(
                f"[Epoch {epoch:03d}] "
                f"train loss={tr.loss:.4f} macro_f1={tr.macro_f1:.4f} | "
                f"val loss={va.loss:.4f} macro_f1={va.macro_f1:.4f} acc={va.acc:.4f}"
            )

            if va.macro_f1 > best_val_macro:
                best_val_macro = float(va.macro_f1)
                best_epoch = int(epoch)
                torch.save(
                    {
                        "epoch": int(epoch),
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "best_val_macro_f1": float(best_val_macro),
                    },
                    ckpt_best,
                )
                save_confusion_csv(cm_val_csv, va.confusion)

        if bool(args.save_last):
            torch.save(
                {
                    "epoch": int(args.num_epochs),
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_macro_f1": float(best_val_macro),
                },
                ckpt_last,
            )

        with history_csv.open("w", encoding="utf-8", newline="") as f:
            fieldnames = list(history_rows[0].keys()) if history_rows else []
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in history_rows:
                writer.writerow(r)

        # Load best model for final evaluation.
        if ckpt_best.exists():
            payload = torch.load(ckpt_best, map_location=device)
            model.load_state_dict(payload["model_state"])

    ordinal_thresholds: Optional[torch.Tensor] = None
    ordinal_threshold_info: Dict[str, float] = {}
    ordinal_threshold_mode = str(args.ordinal_threshold_mode).strip().lower()
    if target_mode == "ordinal":
        if ordinal_threshold_mode == "fixed":
            ordinal_thresholds = torch.full((max(1, int(args.num_classes) - 1),), 0.5, dtype=torch.float32)
            ordinal_threshold_info = {
                "mode": "fixed",
                "supported": 1.0,
                "best_score": 0.0,
                "val_macro_f1": 0.0,
                "val_class1_f1": 0.0,
                "grid_size": 0.0,
            }
        else:
            val_logits, val_labels = collect_highlight_logits(
                model=model,
                loader=val_loader,
                device=device,
                modalities=modalities,
                ball_quality_gate=str(args.ball_quality_gate),
                ball_gate_source=str(args.ball_gate_source),
                ball_gate_min=float(args.ball_gate_min),
                ball_hard_thr=float(args.ball_hard_thr),
            )
            ordinal_thresholds, info = tune_ordinal_thresholds(
                val_logits=val_logits,
                val_y=val_labels,
                num_classes=int(args.num_classes),
                mode=ordinal_threshold_mode,
                thr_min=float(args.ordinal_threshold_min),
                thr_max=float(args.ordinal_threshold_max),
                thr_step=float(args.ordinal_threshold_step),
            )
            ordinal_threshold_info = {"mode": ordinal_threshold_mode, **info}
            print(f"[OrdinalThreshold] mode={ordinal_threshold_mode} values={ordinal_thresholds.tolist()}")
            if float(info.get("supported", 0.0)) > 0.5:
                print(
                    f"[OrdinalThreshold@val] macro_f1={float(info.get('val_macro_f1', 0.0)):.4f} "
                    f"class1_f1={float(info.get('val_class1_f1', 0.0)):.4f} "
                    f"best_score={float(info.get('best_score', 0.0)):.4f}"
                )

    # Final eval on train/val/test using best (or resumed/eval-only) model.
    tr_best = run_epoch(
        model=model,
        loader=train_loader,
        device=device,
        optimizer=None,
        loss_main_fn=loss_main_fn,
        ce_term=ce_term,
        ce_int=ce_int,
        aux_mode=str(args.aux_loss_mode),
        target_mode=target_mode,
        epoch_idx=max(1, best_epoch),
        c_term=float(args.aux_lambda_term),
        c_int=float(args.aux_lambda_intensity),
        grad_clip_norm=float(args.grad_clip_norm),
        num_classes=int(args.num_classes),
        ordinal_thresholds=ordinal_thresholds,
        modalities=modalities,
        ball_quality_gate=str(args.ball_quality_gate),
        ball_gate_source=str(args.ball_gate_source),
        ball_gate_min=float(args.ball_gate_min),
        ball_hard_thr=float(args.ball_hard_thr),
    )
    va_best = run_epoch(
        model=model,
        loader=val_loader,
        device=device,
        optimizer=None,
        loss_main_fn=loss_main_fn,
        ce_term=ce_term,
        ce_int=ce_int,
        aux_mode=str(args.aux_loss_mode),
        target_mode=target_mode,
        epoch_idx=max(1, best_epoch),
        c_term=float(args.aux_lambda_term),
        c_int=float(args.aux_lambda_intensity),
        grad_clip_norm=float(args.grad_clip_norm),
        num_classes=int(args.num_classes),
        ordinal_thresholds=ordinal_thresholds,
        modalities=modalities,
        ball_quality_gate=str(args.ball_quality_gate),
        ball_gate_source=str(args.ball_gate_source),
        ball_gate_min=float(args.ball_gate_min),
        ball_hard_thr=float(args.ball_hard_thr),
    )
    te_best = run_epoch(
        model=model,
        loader=test_loader,
        device=device,
        optimizer=None,
        loss_main_fn=loss_main_fn,
        ce_term=ce_term,
        ce_int=ce_int,
        aux_mode=str(args.aux_loss_mode),
        target_mode=target_mode,
        epoch_idx=max(1, best_epoch),
        c_term=float(args.aux_lambda_term),
        c_int=float(args.aux_lambda_intensity),
        grad_clip_norm=float(args.grad_clip_norm),
        num_classes=int(args.num_classes),
        ordinal_thresholds=ordinal_thresholds,
        modalities=modalities,
        ball_quality_gate=str(args.ball_quality_gate),
        ball_gate_source=str(args.ball_gate_source),
        ball_gate_min=float(args.ball_gate_min),
        ball_hard_thr=float(args.ball_hard_thr),
    )

    save_confusion_csv(cm_test_csv, te_best.confusion)

    final_metrics = {
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_macro),
        "target_mode": target_mode,
        "ordinal_thresholds": (
            [float(x) for x in (ordinal_thresholds.detach().cpu().numpy().tolist() if ordinal_thresholds is not None else [])]
        ),
        "ordinal_threshold_info": ordinal_threshold_info,
        "train": {
            "loss": tr_best.loss,
            "accuracy": tr_best.acc,
            "macro_f1": tr_best.macro_f1,
            "weighted_f1": tr_best.weighted_f1,
            "class1_f1": tr_best.class1_f1,
            "confusion_matrix": tr_best.confusion.tolist(),
        },
        "val": {
            "loss": va_best.loss,
            "accuracy": va_best.acc,
            "macro_f1": va_best.macro_f1,
            "weighted_f1": va_best.weighted_f1,
            "class1_f1": va_best.class1_f1,
            "confusion_matrix": va_best.confusion.tolist(),
        },
        "test": {
            "loss": te_best.loss,
            "accuracy": te_best.acc,
            "macro_f1": te_best.macro_f1,
            "weighted_f1": te_best.weighted_f1,
            "class1_f1": te_best.class1_f1,
            "confusion_matrix": te_best.confusion.tolist(),
        },
        "paths": {
            "best_ckpt": str(ckpt_best),
            "last_ckpt": str(ckpt_last) if ckpt_last.exists() else "",
            "history_csv": str(history_csv) if history_csv.exists() else "",
            "metrics_json": str(metrics_json),
            "confusion_test_csv": str(cm_test_csv),
            "confusion_val_best_csv": str(cm_val_csv) if cm_val_csv.exists() else "",
        },
    }
    metrics_json.write_text(json.dumps(final_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[Done] Stage-A training/eval finished.")
    print(f"[Output] {metrics_json}")
    print(
        f"[Test] acc={te_best.acc:.4f} macro_f1={te_best.macro_f1:.4f} "
        f"weighted_f1={te_best.weighted_f1:.4f} class1_f1={te_best.class1_f1:.4f}"
    )


if __name__ == "__main__":
    main()

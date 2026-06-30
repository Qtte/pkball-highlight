#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run binary sanity checks for Task1 Stage-A. "
            "It rewrites manifest target_label and launches train_task1_stage_a.py with --num-classes 2."
        )
    )
    p.add_argument("--cache-manifest", default="cache/task1_v2_v1/manifest.csv")
    p.add_argument("--output-dir", default="runs/task1_binary_sanity")
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--python-exe", default=sys.executable)
    p.add_argument("--train-script", default="scripts/train_task1_stage_a.py")
    p.add_argument(
        "--tasks",
        default="2_vs_01,12_vs_0",
        help=(
            "Comma-separated tasks. Supported: "
            "2_vs_01 (positive=label2), "
            "12_vs_0 (positive=label1or2)."
        ),
    )
    p.add_argument("--label-column", default="highlight_label")

    # forwarded training args
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-epochs", type=int, default=30)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--ff-dim", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--class-weight-mode", choices=["none", "balanced"], default="balanced")
    p.add_argument(
        "--fusion-mode",
        choices=["concat", "pose_guided", "kinematics_guided"],
        default="concat",
    )
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--no-normalize", action="store_false", dest="normalize")
    p.set_defaults(normalize=True)
    p.add_argument("--save-last", action="store_true")
    return p.parse_args()


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(path: Path, rows: List[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def run_cmd(cmd: List[str], cwd: Path) -> None:
    print("[Run]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def parse_tasks(raw: str) -> List[str]:
    items = [x.strip() for x in str(raw).split(",") if x.strip()]
    if not items:
        raise ValueError("no tasks provided")
    allowed = {"2_vs_01", "12_vs_0"}
    bad = [x for x in items if x not in allowed]
    if bad:
        raise ValueError(f"unsupported tasks: {bad}, allowed={sorted(allowed)}")
    return items


def map_binary(label: int, task: str) -> int:
    if task == "2_vs_01":
        return 1 if label == 2 else 0
    if task == "12_vs_0":
        return 1 if label in {1, 2} else 0
    raise ValueError(f"unknown task: {task}")


def get_label(row: Dict[str, str], label_col: str) -> int:
    if label_col in row and str(row.get(label_col, "")).strip() != "":
        return int(row[label_col])
    if "highlight_label" in row and str(row.get("highlight_label", "")).strip() != "":
        return int(row["highlight_label"])
    raise KeyError(f"missing label column: {label_col}")


def split_positive_stats(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for split_name in ["train", "val", "test"]:
        rr = [r for r in rows if str(r.get("split", "")).strip().lower() == split_name]
        if not rr:
            out[split_name] = {"n": 0.0, "pos": 0.0, "pos_ratio": 0.0}
            continue
        y = np.asarray([int(r["target_label"]) for r in rr], dtype=np.int64)
        pos = int(np.sum(y == 1))
        out[split_name] = {
            "n": float(len(rr)),
            "pos": float(pos),
            "pos_ratio": float(pos / max(len(rr), 1)),
        }
    return out


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    manifest_path = (repo_root / args.cache_manifest).resolve() if not Path(args.cache_manifest).is_absolute() else Path(args.cache_manifest)
    out_dir = (repo_root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_script = (repo_root / args.train_script).resolve() if not Path(args.train_script).is_absolute() else Path(args.train_script)
    if not train_script.exists():
        raise FileNotFoundError(f"train script not found: {train_script}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"cache manifest not found: {manifest_path}")

    rows = read_manifest(manifest_path)
    if not rows:
        raise RuntimeError(f"empty manifest: {manifest_path}")

    tasks = parse_tasks(args.tasks)
    label_col = str(args.label_column).strip()

    metrics_table: List[Dict[str, float]] = []
    task_summaries: List[Dict[str, object]] = []

    base_fieldnames = list(rows[0].keys())
    if "target_label" not in base_fieldnames:
        base_fieldnames = base_fieldnames + ["target_label"]

    for task_idx, task in enumerate(tasks, start=1):
        mapped_rows: List[Dict[str, str]] = []
        for r in rows:
            y = get_label(r, label_col=label_col)
            rr = dict(r)
            rr["target_label"] = str(map_binary(y, task=task))
            mapped_rows.append(rr)

        pos_stats = split_positive_stats(mapped_rows)

        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        task_manifest = task_dir / "manifest_binary.csv"
        run_dir = task_dir / "run"
        write_manifest(task_manifest, mapped_rows, fieldnames=base_fieldnames)

        cmd = [
            str(args.python_exe),
            str(train_script),
            "--cache-manifest",
            str(task_manifest),
            "--output-dir",
            str(run_dir),
            "--seed",
            str(int(args.seed) + task_idx),
            "--device",
            str(args.device),
            "--batch-size",
            str(int(args.batch_size)),
            "--num-epochs",
            str(int(args.num_epochs)),
            "--num-workers",
            str(int(args.num_workers)),
            "--lr",
            str(float(args.lr)),
            "--weight-decay",
            str(float(args.weight_decay)),
            "--dropout",
            str(float(args.dropout)),
            "--hidden-dim",
            str(int(args.hidden_dim)),
            "--ff-dim",
            str(int(args.ff_dim)),
            "--num-layers",
            str(int(args.num_layers)),
            "--num-heads",
            str(int(args.num_heads)),
            "--class-weight-mode",
            str(args.class_weight_mode),
            "--aux-loss-mode",
            "none",
            "--fusion-mode",
            str(args.fusion_mode),
            "--num-classes",
            "2",
            "--label-column",
            str(label_col),
        ]
        if bool(args.normalize):
            cmd.append("--normalize")
        else:
            cmd.append("--no-normalize")
        if bool(args.save_last):
            cmd.append("--save-last")

        run_cmd(cmd, cwd=repo_root)

        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"metrics not found: {metrics_path}")
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        test = m["test"]
        one = {
            "task": task,
            "best_epoch": float(m.get("best_epoch", 0)),
            "best_val_macro_f1": float(m.get("best_val_macro_f1", 0.0)),
            "test_accuracy": float(test.get("accuracy", 0.0)),
            "test_macro_f1": float(test.get("macro_f1", 0.0)),
            "test_weighted_f1": float(test.get("weighted_f1", 0.0)),
            "test_class1_f1": float(test.get("class1_f1", 0.0)),
        }
        metrics_table.append(one)
        task_summaries.append(
            {
                "task": task,
                "label_map": (
                    "positive=2, negative=0/1"
                    if task == "2_vs_01"
                    else "positive=1/2, negative=0"
                ),
                "manifest_path": str(task_manifest),
                "metrics_path": str(metrics_path),
                "positive_stats": pos_stats,
                "metrics": one,
            }
        )

    summary = {
        "source_manifest": str(manifest_path),
        "tasks": task_summaries,
    }

    summary_json = out_dir / "binary_sanity_summary.json"
    summary_csv = out_dir / "binary_sanity_metrics.csv"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "task",
            "best_epoch",
            "best_val_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "test_weighted_f1",
            "test_class1_f1",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in metrics_table:
            w.writerow(r)

    print(f"[Done] binary sanity tasks={len(tasks)}")
    print(f"[Output] {summary_json}")
    print(f"[Output] {summary_csv}")


if __name__ == "__main__":
    main()

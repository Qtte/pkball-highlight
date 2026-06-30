import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import folder_to_rallies_json as frj


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract hit events (time_sec, p_hit) from one video using "
            "YAMNet-based binary checkpoint. This script does not require trajectory JSON."
        )
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument(
        "--output-dir",
        default="highlight_dataset3/hit_events",
        help="Output directory.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional output CSV path. Default: <output-dir>/<video-stem>.hit_events.csv",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional output JSON path. Default: <output-dir>/<video-stem>.hit_events.json",
    )

    # Inference config (same defaults as existing pipeline)
    parser.add_argument("--checkpoint", default="hit_ckpt_transfer_dataset0327_stratified_20260327_e12.pt")
    parser.add_argument("--v3-backbone", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patch-hop-seconds", type=float, default=0.08)
    parser.add_argument("--expand-seconds", type=float, default=0.00)
    parser.add_argument("--highpass-hz", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.18)
    parser.add_argument("--event-min-gap-seconds", type=float, default=0.08)

    parser.add_argument("--candidate-boost", action="store_true")
    parser.add_argument("--no-candidate-boost", action="store_false", dest="candidate_boost")
    parser.set_defaults(candidate_boost=True)
    parser.add_argument("--candidate-quantile", type=float, default=0.997)
    parser.add_argument("--candidate-min-quantile", type=float, default=0.965)
    parser.add_argument("--candidate-min-gap-seconds", type=float, default=0.05)
    parser.add_argument("--candidate-max-peaks", type=int, default=700)
    parser.add_argument(
        "--candidate-score-mode",
        choices=["onset", "energy", "hybrid"],
        default="hybrid",
    )
    parser.add_argument("--candidate-energy-weight", type=float, default=1.0)
    parser.add_argument("--candidate-onset-weight", type=float, default=2.5)
    parser.add_argument("--candidate-max-region-ms", type=float, default=200.0)

    parser.add_argument("--candidate-auto-relax", action="store_true")
    parser.add_argument(
        "--no-candidate-auto-relax",
        action="store_false",
        dest="candidate_auto_relax",
    )
    parser.set_defaults(candidate_auto_relax=True)
    parser.add_argument("--candidate-min-peaks", type=int, default=48)
    parser.add_argument("--candidate-offset-seconds", type=float, default=0.18)
    parser.add_argument("--candidate-highpass-hz", type=float, default=2200.0)
    parser.add_argument("--candidate-radius-seconds", type=float, default=0.40)

    return parser.parse_args()


def validate_args(args):
    if args.threshold < 0 or args.threshold > 1:
        raise ValueError("--threshold must be in [0, 1]")
    if args.event_min_gap_seconds <= 0:
        raise ValueError("--event-min-gap-seconds must be > 0")
    if args.candidate_quantile <= 0 or args.candidate_quantile >= 1:
        raise ValueError("--candidate-quantile must be in (0,1)")
    if args.candidate_min_quantile <= 0 or args.candidate_min_quantile >= 1:
        raise ValueError("--candidate-min-quantile must be in (0,1)")
    if args.candidate_min_quantile > args.candidate_quantile:
        raise ValueError("--candidate-min-quantile must be <= --candidate-quantile")


def main():
    args = parse_args()
    validate_args(args)

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = Path(args.output_csv) if args.output_csv else (out_dir / f"{video_path.stem}.hit_events.csv")
    out_json = Path(args.output_json) if args.output_json else (out_dir / f"{video_path.stem}.hit_events.json")

    infer_args = frj.make_infer_args(video_path=video_path, args=args)

    t0 = time.time()
    hit_events = frj.infer_hit_events_resilient(infer_args)
    if not hit_events:
        raise RuntimeError(
            "No hit events extracted. Try lowering --threshold (e.g., 0.18)."
        )

    frj.save_hit_events_csv(hit_events, out_csv)

    payload = {
        "source_video": str(video_path),
        "num_hit_events": int(len(hit_events)),
        "elapsed_sec": round(time.time() - t0, 3),
        "params": {
            "checkpoint": str(args.checkpoint),
            "threshold": float(args.threshold),
            "event_min_gap_seconds": float(args.event_min_gap_seconds),
            "patch_hop_seconds": float(args.patch_hop_seconds),
            "expand_seconds": float(args.expand_seconds),
            "candidate_boost": bool(args.candidate_boost),
        },
        "hit_events": [
            {
                "time_sec": float(ev["time_sec"]),
                "p_hit": float(ev["p_hit"]),
            }
            for ev in hit_events
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Done] hits={len(hit_events)} elapsed={payload['elapsed_sec']:.1f}s")
    print(f"[Output] {out_csv}")
    print(f"[Output] {out_json}")


if __name__ == "__main__":
    main()




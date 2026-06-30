import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-video default workflow: "
            "video -> (visual gameplay gate + audio hits) -> rallies -> target JSON."
        )
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument(
        "--output-dir",
        default="trajectory2d_outputs/cross_video",
        help="Output directory.",
    )
    parser.add_argument(
        "--match-id",
        default=None,
        help="Target rally_id prefix. Default: video stem.",
    )
    parser.add_argument(
        "--target-json",
        default=None,
        help="Optional output target JSON path. Default: <output-dir>/<stem>.target.json",
    )
    parser.add_argument(
        "--trajectory-json",
        default=None,
        help="Optional trajectory JSON only for fps/frame conversion in target format.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Fallback FPS when trajectory fps is unavailable.",
    )

    # Audio model / recall control
    parser.add_argument(
        "--checkpoint",
        default="hit_ckpt_transfer_dataset0327_stratified_20260327_e12.pt",
    )
    parser.add_argument("--audio-threshold", type=float, default=0.24)
    parser.add_argument("--event-min-gap-seconds", type=float, default=0.12)
    parser.add_argument("--patch-hop-seconds", type=float, default=0.12)
    parser.add_argument("--expand-seconds", type=float, default=0.00)

    # Minimal split params that matter most across videos
    parser.add_argument("--prob-threshold", type=float, default=0.30)
    parser.add_argument("--max-hit-gap-seconds", type=float, default=3.6)
    parser.add_argument("--min-hits-per-rally", type=int, default=3)
    parser.add_argument("--min-rally-duration", type=float, default=1.4)
    parser.add_argument("--internal-split-gap-seconds", type=float, default=1.6)
    parser.add_argument("--internal-split-max-side-hits", type=int, default=3)
    parser.add_argument("--internal-split-min-cluster-hits", type=int, default=7)

    # Visual gate defaults
    parser.add_argument("--frame-step-seconds", type=float, default=0.10)
    parser.add_argument("--interval-margin-seconds", type=float, default=0.10)

    # Merge split and tail defaults
    parser.add_argument("--merge-split-min-duration-seconds", type=float, default=10.0)
    parser.add_argument("--merge-split-max-valid-coverage", type=float, default=0.70)
    parser.add_argument("--merge-split-min-gap-seconds", type=float, default=2.4)
    parser.add_argument("--merge-split-min-hits-per-side", type=int, default=3)

    parser.add_argument("--flow-tail", dest="flow_tail", action="store_true")
    parser.add_argument("--no-flow-tail", dest="flow_tail", action="store_false")
    parser.set_defaults(flow_tail=True)
    parser.add_argument("--tail-max-extend-seconds", type=float, default=2.8)
    parser.add_argument("--tail-inactive-stop-seconds", type=float, default=1.0)
    parser.add_argument("--tail-next-hit-guard-seconds", type=float, default=0.08)
    parser.add_argument("--tail-min-extend-seconds", type=float, default=0.10)

    parser.add_argument("--pre-pad-seconds", type=float, default=0.35)
    parser.add_argument("--post-pad-seconds", type=float, default=0.55)
    parser.add_argument(
        "--video-duration-seconds",
        type=float,
        default=0.0,
        help="Optional video duration clamp passed to rally split stage.",
    )

    parser.add_argument("--audio-cpu", action="store_true", help="Force audio inference on CPU.")
    parser.add_argument(
        "--extract-audio-always",
        action="store_true",
        help="Always re-run hit extraction even when hit CSV already exists.",
    )

    return parser.parse_args()


def run_cmd(cmd: Sequence[str]) -> None:
    print("[Run]", " ".join(str(x) for x in cmd))
    subprocess.run(list(cmd), check=True)


def main() -> None:
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    match_id = str(args.match_id or stem)

    gameplay_csv = out_dir / f"{stem}.cross.gameplay.csv"
    rallies_json = out_dir / f"{stem}.cross.rallies.json"
    rallies_csv = out_dir / f"{stem}.cross.rallies.csv"
    debug_json = out_dir / f"{stem}.cross.debug.json"
    hit_csv = out_dir / f"{stem}.cross.hit_events.csv"
    hit_json = out_dir / f"{stem}.cross.hit_events.json"
    target_json = Path(args.target_json) if args.target_json else (out_dir / f"{stem}.target.json")

    # Stage 1: lightweight gameplay gating + audio-driven rally split.
    # Keep this stage constrained to a small set of cross-video stable parameters.
    cmd1: List[str] = [
        sys.executable,
        "scripts/video_to_gameplay_rallies_light.py",
        "--video",
        str(video_path),
        "--output-dir",
        str(out_dir),
        "--gameplay-csv",
        str(gameplay_csv),
        "--rallies-json",
        str(rallies_json),
        "--rallies-csv",
        str(rallies_csv),
        "--debug-json",
        str(debug_json),
        "--hit-events-csv",
        str(hit_csv),
        "--hit-events-json",
        str(hit_json),
        "--checkpoint",
        str(args.checkpoint),
        "--audio-threshold",
        str(args.audio_threshold),
        "--event-min-gap-seconds",
        str(args.event_min_gap_seconds),
        "--patch-hop-seconds",
        str(args.patch_hop_seconds),
        "--expand-seconds",
        str(args.expand_seconds),
        "--candidate-score-mode",
        "onset",
        "--candidate-onset-weight",
        "3.0",
        "--candidate-energy-weight",
        "0.8",
        "--candidate-quantile",
        "0.997",
        "--candidate-min-quantile",
        "0.95",
        "--candidate-min-gap-seconds",
        "0.06",
        "--candidate-max-region-ms",
        "240",
        "--candidate-min-peaks",
        "64",
        "--candidate-highpass-hz",
        "2200",
        "--candidate-radius-seconds",
        "0.35",
        "--candidate-offset-seconds",
        "0.00",
        "--frame-step-seconds",
        str(args.frame_step_seconds),
        "--gameplay-gate-mode",
        "hard",
        "--interval-margin-seconds",
        str(args.interval_margin_seconds),
        "--min-valid-coverage",
        "0.0",
        "--prob-threshold",
        str(args.prob_threshold),
        "--max-hit-gap-seconds",
        str(args.max_hit_gap_seconds),
        "--min-hits-per-rally",
        str(args.min_hits_per_rally),
        "--min-rally-duration",
        str(args.min_rally_duration),
        "--internal-split-gap-seconds",
        str(args.internal_split_gap_seconds),
        "--internal-split-max-side-hits",
        str(args.internal_split_max_side_hits),
        "--internal-split-min-cluster-hits",
        str(args.internal_split_min_cluster_hits),
        "--merge-split-camera-cut",
        "--merge-split-min-duration-seconds",
        str(args.merge_split_min_duration_seconds),
        "--merge-split-max-valid-coverage",
        str(args.merge_split_max_valid_coverage),
        "--merge-split-min-gap-seconds",
        str(args.merge_split_min_gap_seconds),
        "--merge-split-min-hits-per-side",
        str(args.merge_split_min_hits_per_side),
        "--tail-max-extend-seconds",
        str(args.tail_max_extend_seconds),
        "--tail-inactive-stop-seconds",
        str(args.tail_inactive_stop_seconds),
        "--tail-next-hit-guard-seconds",
        str(args.tail_next_hit_guard_seconds),
        "--tail-min-extend-seconds",
        str(args.tail_min_extend_seconds),
        "--pre-pad-seconds",
        str(args.pre_pad_seconds),
        "--post-pad-seconds",
        str(args.post_pad_seconds),
        "--clamp-to-gameplay-interval",
        "--round-decimals",
        "3",
    ]

    if args.flow_tail:
        cmd1.append("--flow-tail")
    else:
        cmd1.append("--no-flow-tail")

    if args.audio_cpu:
        cmd1.append("--audio-cpu")
    if args.extract_audio_always:
        cmd1.append("--extract-audio-always")
    if float(args.video_duration_seconds) > 0:
        cmd1.extend(["--video-duration-seconds", str(args.video_duration_seconds)])

    run_cmd(cmd1)

    # Stage 2: convert split JSON into target JSON schema.
    cmd2: List[str] = [
        sys.executable,
        "scripts/convert_rallies_format.py",
        "--input-rallies-json",
        str(rallies_json),
        "--output-json",
        str(target_json),
        "--match-id",
        match_id,
        "--fps",
        str(args.fps),
    ]
    if args.trajectory_json:
        cmd2.extend(["--trajectory-json", str(args.trajectory_json)])
    run_cmd(cmd2)

    used_params = {
        "audio_threshold": float(args.audio_threshold),
        "prob_threshold": float(args.prob_threshold),
        "max_hit_gap_seconds": float(args.max_hit_gap_seconds),
        "min_hits_per_rally": int(args.min_hits_per_rally),
        "min_rally_duration": float(args.min_rally_duration),
        "internal_split_gap_seconds": float(args.internal_split_gap_seconds),
        "internal_split_max_side_hits": int(args.internal_split_max_side_hits),
        "internal_split_min_cluster_hits": int(args.internal_split_min_cluster_hits),
        "gameplay_gate_mode": "hard",
        "flow_tail": bool(args.flow_tail),
    }

    print("[Done] cross-video workflow completed")
    print(f"[Output] {hit_csv}")
    print(f"[Output] {gameplay_csv}")
    print(f"[Output] {rallies_json}")
    print(f"[Output] {target_json}")
    print(f"[Params] {json.dumps(used_params, ensure_ascii=False)}")


if __name__ == "__main__":
    main()

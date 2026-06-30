import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torchaudio

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.params as params
from src.feature_extraction import WaveformToMelSpec
from scripts import play_video_with_hit_inference as pvi
from scripts import segment_highlights as sh
from scripts import split_rallies as sr


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Batch workflow: video folder -> audio hit inference -> rally clustering -> "
            "per-video rallies JSON."
        )
    )
    parser.add_argument("--video-dir", required=True, help="Input video folder path.")
    parser.add_argument(
        "--output-dir",
        default="rally_json_outputs_compact",
        help="Output folder for per-video JSON/CSV files.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan video-dir for video files.",
    )
    parser.add_argument(
        "--exts",
        default=".mp4,.mkv,.mov,.avi,.webm",
        help="Comma-separated video extensions to include.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="Optional cap for number of videos to process. <=0 means no limit.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output JSON files.",
    )

    # Audio hit inference config (same defaults as segment_highlights.py)
    parser.add_argument("--checkpoint", default="hit_ckpt_transfer_from50_20260324_e10.pt")
    parser.add_argument("--v3-backbone", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patch-hop-seconds", type=float, default=0.12)
    parser.add_argument("--expand-seconds", type=float, default=0.24)
    parser.add_argument("--highpass-hz", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.33)
    parser.add_argument("--event-min-gap-seconds", type=float, default=0.18)

    parser.add_argument("--candidate-boost", action="store_true")
    parser.add_argument("--no-candidate-boost", action="store_false", dest="candidate_boost")
    parser.set_defaults(candidate_boost=True)
    parser.add_argument("--candidate-quantile", type=float, default=0.999)
    parser.add_argument("--candidate-min-quantile", type=float, default=0.975)
    parser.add_argument("--candidate-min-gap-seconds", type=float, default=0.08)
    parser.add_argument("--candidate-max-peaks", type=int, default=300)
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
    parser.add_argument("--candidate-radius-seconds", type=float, default=0.30)

    # Rally clustering config
    parser.add_argument("--max-hit-gap-seconds", type=float, default=3.5)
    parser.add_argument("--min-hits-per-rally", type=int, default=4)
    parser.add_argument("--min-rally-duration", type=float, default=2.5)
    parser.add_argument("--round-decimals", type=int, default=3)
    parser.add_argument(
        "--pre-pad-seconds",
        type=float,
        default=1.0,
        help="Padding before rally start for clip boundaries.",
    )
    parser.add_argument(
        "--post-pad-seconds",
        type=float,
        default=1.5,
        help="Padding after rally end for clip boundaries.",
    )

    # Output controls
    parser.add_argument(
        "--save-hit-events-csv",
        action="store_true",
        help="Save per-video inferred hit events CSV.",
    )
    parser.add_argument(
        "--save-rallies-csv",
        action="store_true",
        help="Save per-video rallies CSV.",
    )
    parser.add_argument(
        "--summary-json",
        default="run_summary.json",
        help="Run summary file name under output-dir.",
    )
    return parser.parse_args()


def validate_args(args):
    if args.threshold < 0 or args.threshold > 1:
        raise ValueError("--threshold must be in [0, 1]")
    if args.event_min_gap_seconds <= 0:
        raise ValueError("--event-min-gap-seconds must be > 0")
    if args.max_hit_gap_seconds <= 0:
        raise ValueError("--max-hit-gap-seconds must be > 0")
    if args.min_hits_per_rally <= 0:
        raise ValueError("--min-hits-per-rally must be > 0")
    if args.min_rally_duration <= 0:
        raise ValueError("--min-rally-duration must be > 0")
    if args.round_decimals < 0:
        raise ValueError("--round-decimals must be >= 0")
    if args.pre_pad_seconds < 0 or args.post_pad_seconds < 0:
        raise ValueError("--pre-pad-seconds and --post-pad-seconds must be >= 0")
    if args.candidate_quantile <= 0 or args.candidate_quantile >= 1:
        raise ValueError("--candidate-quantile must be in (0,1)")
    if args.candidate_min_quantile <= 0 or args.candidate_min_quantile >= 1:
        raise ValueError("--candidate-min-quantile must be in (0,1)")
    if args.candidate_min_quantile > args.candidate_quantile:
        raise ValueError("--candidate-min-quantile must be <= --candidate-quantile")


def collect_videos(video_dir: Path, recursive: bool, exts: List[str]) -> List[Path]:
    if recursive:
        files = [p for p in video_dir.rglob("*") if p.is_file()]
    else:
        files = [p for p in video_dir.glob("*") if p.is_file()]

    ext_set = {e.lower() for e in exts}
    videos = [p for p in files if p.suffix.lower() in ext_set]
    videos.sort()
    return videos


def make_infer_args(video_path: Path, args) -> SimpleNamespace:
    return SimpleNamespace(
        video=str(video_path),
        checkpoint=args.checkpoint,
        v3_backbone=args.v3_backbone,
        cpu=args.cpu,
        batch_size=args.batch_size,
        patch_hop_seconds=args.patch_hop_seconds,
        expand_seconds=args.expand_seconds,
        highpass_hz=args.highpass_hz,
        threshold=args.threshold,
        event_min_gap_seconds=args.event_min_gap_seconds,
        candidate_boost=args.candidate_boost,
        candidate_quantile=args.candidate_quantile,
        candidate_min_quantile=args.candidate_min_quantile,
        candidate_min_gap_seconds=args.candidate_min_gap_seconds,
        candidate_max_peaks=args.candidate_max_peaks,
        candidate_score_mode=args.candidate_score_mode,
        candidate_energy_weight=args.candidate_energy_weight,
        candidate_onset_weight=args.candidate_onset_weight,
        candidate_max_region_ms=args.candidate_max_region_ms,
        candidate_auto_relax=args.candidate_auto_relax,
        candidate_min_peaks=args.candidate_min_peaks,
        candidate_offset_seconds=args.candidate_offset_seconds,
        candidate_highpass_hz=args.candidate_highpass_hz,
        candidate_radius_seconds=args.candidate_radius_seconds,
    )


def load_audio_with_ffmpeg_raw(video_path: str, sample_rate: int) -> Tuple[torch.Tensor, int]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    if pcm.size == 0:
        raise RuntimeError(f"ffmpeg extracted empty audio stream: {video_path}")
    wav = torch.from_numpy(pcm.copy()).unsqueeze(0)
    return wav, sample_rate


def infer_hit_events_resilient(args) -> List[Dict[str, float]]:
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Inference] device={device}")
    model = pvi.load_binary_model(
        checkpoint_path=str(ckpt_path),
        use_v3=args.v3_backbone,
        device=device,
    )

    try:
        wav, sr = pvi.load_audio_from_video(str(args.video))
    except Exception as exc:
        print(f"[Audio] primary loader failed: {exc}")
        print("[Audio] fallback to ffmpeg raw PCM loader.")
        wav, sr = load_audio_with_ffmpeg_raw(str(args.video), sample_rate=int(params.SAMPLE_RATE))

    wav_raw = wav
    wav_infer = wav_raw
    if args.highpass_hz > 0:
        print(f"[Inference] base highpass={args.highpass_hz:.1f}Hz")
        wav_infer = torchaudio.functional.highpass_biquad(
            wav_infer,
            sample_rate=sr,
            cutoff_freq=float(args.highpass_hz),
        )

    params.PATCH_HOP_LENGTH = float(args.patch_hop_seconds)
    waveform_transform = WaveformToMelSpec(device)
    patch_times, hit_probs = pvi.build_timeline(
        model=model,
        waveform_transform=waveform_transform,
        wav=wav_infer,
        sr=sr,
        device=device,
        batch_size=args.batch_size,
    )
    hit_probs = pvi.temporal_max_expand(
        hit_probs=hit_probs,
        hop_seconds=float(args.patch_hop_seconds),
        expand_seconds=float(args.expand_seconds),
    )

    if args.candidate_boost:
        candidate_streams = [("base", wav_infer.mean(dim=0).detach().cpu())]
        if args.candidate_highpass_hz > 0:
            candidate_wav_hp = torchaudio.functional.highpass_biquad(
                wav_raw,
                sample_rate=sr,
                cutoff_freq=float(args.candidate_highpass_hz),
            )
            candidate_streams.append(
                (
                    f"hp{int(round(args.candidate_highpass_hz))}",
                    candidate_wav_hp.mean(dim=0).detach().cpu(),
                )
            )

        candidate_sets = []
        for source_name, waveform_1d in candidate_streams:
            times, scores, threshold, quantile = pvi.detect_peak_candidates(
                waveform_1d=waveform_1d,
                sample_rate=sr,
                threshold_quantile=float(args.candidate_quantile),
                min_quantile=float(args.candidate_min_quantile),
                min_gap_seconds=float(args.candidate_min_gap_seconds),
                max_peaks=int(args.candidate_max_peaks),
                mode=args.candidate_score_mode,
                auto_relax=bool(args.candidate_auto_relax),
                min_target_peaks=int(args.candidate_min_peaks),
                energy_weight=float(args.candidate_energy_weight),
                onset_weight=float(args.candidate_onset_weight),
                max_region_ms=float(args.candidate_max_region_ms),
            )
            print(
                f"[Candidate:{source_name}] quantile={quantile:.4f} "
                f"threshold={threshold:.6f} peaks={len(times)}"
            )
            if len(times) > 0:
                candidate_sets.append((source_name, times, scores))

        merge_gap = max(0.03, float(args.candidate_min_gap_seconds) * 0.75)
        merged_times, _, _ = pvi.merge_candidate_sets(
            candidate_sets=candidate_sets,
            merge_gap_seconds=merge_gap,
            max_peaks=int(args.candidate_max_peaks),
        )
        if len(merged_times) > 0:
            rescored = []
            for _, waveform_1d in candidate_streams:
                probs = pvi.score_candidate_clips(
                    model=model,
                    waveform_transform=waveform_transform,
                    waveform_1d=waveform_1d,
                    sample_rate=sr,
                    candidate_times=merged_times,
                    device=device,
                    batch_size=args.batch_size,
                    clip_sec=params.PATCH_WINDOW_LENGTH,
                    offset_seconds=float(args.candidate_offset_seconds),
                )
                rescored.append(probs)

            prob_matrix = np.stack(rescored, axis=0)
            candidate_probs = np.max(prob_matrix, axis=0)
            hit_probs = pvi.apply_candidate_boost(
                patch_times=patch_times,
                hit_probs=hit_probs,
                candidate_times=merged_times,
                candidate_probs=candidate_probs,
                radius_seconds=float(args.candidate_radius_seconds),
            )
            print(
                f"[Candidate] merged={len(merged_times)} "
                f"fused_p_hit(max)={float(candidate_probs.max()):.3f}"
            )

    events = sh.extract_hit_events_from_timeline(
        patch_times=patch_times,
        hit_probs=hit_probs,
        threshold=float(args.threshold),
        min_gap_seconds=float(args.event_min_gap_seconds),
    )
    print(
        f"[Inference] extracted_hit_events={len(events)} "
        f"threshold={args.threshold:.3f} min_gap={args.event_min_gap_seconds:.3f}s"
    )
    return events


def format_seconds_mmss(seconds: float, decimals: int = 3) -> str:
    if not math.isfinite(float(seconds)):
        return ""
    dec = max(0, int(decimals))
    scale = 10 ** dec
    sign = "-" if float(seconds) < 0 else ""
    total_units = int(round(abs(float(seconds)) * scale))
    minutes, rem = divmod(total_units, 60 * scale)
    sec_int, frac = divmod(rem, scale)
    if dec > 0:
        return f"{sign}{minutes:02d}:{sec_int:02d}.{frac:0{dec}d}"
    return f"{sign}{minutes:02d}:{sec_int:02d}"


def save_hit_events_csv(hit_events: List[Dict[str, float]], output_csv: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["time_sec", "time_mmss", "p_hit"])
        writer.writeheader()
        for ev in hit_events:
            t_sec = float(ev["time_sec"])
            writer.writerow(
                {
                    "time_sec": f"{t_sec:.6f}",
                    "time_mmss": format_seconds_mmss(t_sec, 3),
                    "p_hit": f"{float(ev['p_hit']):.6f}",
                }
            )


def apply_clip_padding(
    rallies: List[Dict[str, float]],
    video_duration: float,
    pre_pad_seconds: float,
    post_pad_seconds: float,
) -> List[Dict[str, float]]:
    padded: List[Dict[str, float]] = []
    for row in rallies:
        enriched = dict(row)
        clip_start = max(0.0, float(enriched["start_sec"]) - float(pre_pad_seconds))
        clip_end = min(video_duration, float(enriched["end_sec"]) + float(post_pad_seconds))
        if clip_end <= clip_start:
            clip_end = min(video_duration, clip_start + 0.1)
        enriched["clip_start_sec"] = float(clip_start)
        enriched["clip_end_sec"] = float(clip_end)
        enriched["clip_duration_sec"] = float(clip_end - clip_start)
        padded.append(enriched)
    return padded


def make_payload(
    video_path: Path,
    rallies: List[Dict[str, float]],
    hit_events_count: int,
    video_duration: float,
    args,
):
    return {
        "source_video": str(video_path),
        "params": {
            "threshold": float(args.threshold),
            "event_min_gap_seconds": float(args.event_min_gap_seconds),
            "max_hit_gap_seconds": float(args.max_hit_gap_seconds),
            "min_hits_per_rally": int(args.min_hits_per_rally),
            "min_rally_duration": float(args.min_rally_duration),
            "round_decimals": int(args.round_decimals),
            "pre_pad_seconds": float(args.pre_pad_seconds),
            "post_pad_seconds": float(args.post_pad_seconds),
        },
        "video_duration_sec": round(float(video_duration), int(args.round_decimals)),
        "num_hit_events": int(hit_events_count),
        "num_rallies": int(len(rallies)),
        # Strict rally boundaries (first hit to last hit).
        "rally": [
            [
                round(float(r["start_sec"]), int(args.round_decimals)),
                round(float(r["end_sec"]), int(args.round_decimals)),
            ]
            for r in rallies
        ],
        # Padded clip boundaries for playback/export.
        "rally_clip": [
            [
                round(float(r["clip_start_sec"]), int(args.round_decimals)),
                round(float(r["clip_end_sec"]), int(args.round_decimals)),
            ]
            for r in rallies
        ],
        "rallies": [
            {
                "rally_id": int(r["rally_id"]),
                "cluster_id": int(r["cluster_id"]),
                "start_sec": round(float(r["start_sec"]), int(args.round_decimals)),
                "end_sec": round(float(r["end_sec"]), int(args.round_decimals)),
                "duration_sec": round(
                    float(r["duration_sec"]), int(args.round_decimals)
                ),
                "clip_start_sec": round(
                    float(r["clip_start_sec"]), int(args.round_decimals)
                ),
                "clip_end_sec": round(
                    float(r["clip_end_sec"]), int(args.round_decimals)
                ),
                "clip_duration_sec": round(
                    float(r["clip_duration_sec"]), int(args.round_decimals)
                ),
                "num_hits": int(r["num_hits"]),
                "density": round(float(r["density"]), 6),
                "mean_p_hit": round(float(r["mean_p_hit"]), 6),
                "max_p_hit": round(float(r["max_p_hit"]), 6),
                "hit_times": [
                    round(float(t), int(args.round_decimals)) for t in r["hit_times"]
                ],
            }
            for r in rallies
        ],
    }


def main():
    args = parse_args()
    validate_args(args)

    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)
    if not video_dir.exists() or not video_dir.is_dir():
        raise FileNotFoundError(f"video-dir not found or not a directory: {video_dir}")

    exts = [e.strip().lower() for e in args.exts.split(",") if e.strip()]
    videos = collect_videos(video_dir, recursive=bool(args.recursive), exts=exts)
    if args.max_videos > 0:
        videos = videos[: args.max_videos]

    if not videos:
        raise RuntimeError(
            f"No videos found in {video_dir} with exts: {', '.join(exts)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Input] video_dir={video_dir} files={len(videos)}")
    print(f"[Output] output_dir={output_dir}")

    run_start = time.time()
    records = []

    for idx, video_path in enumerate(videos, start=1):
        rel = video_path.relative_to(video_dir)
        out_subdir = output_dir / rel.parent
        json_path = out_subdir / f"{video_path.stem}.rallies.json"
        csv_path = out_subdir / f"{video_path.stem}.rallies.csv"
        hit_csv_path = out_subdir / f"{video_path.stem}.hit_events.csv"

        if json_path.exists() and not args.overwrite:
            print(f"[{idx}/{len(videos)}] skip existing: {json_path}")
            records.append(
                {
                    "video": str(video_path),
                    "status": "skipped_exists",
                    "output_json": str(json_path),
                    "num_hit_events": None,
                    "num_rallies": None,
                    "elapsed_sec": 0.0,
                    "error": "",
                }
            )
            continue

        out_subdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[{idx}/{len(videos)}] processing: {video_path}")
        try:
            infer_args = make_infer_args(video_path=video_path, args=args)
            hit_events = infer_hit_events_resilient(infer_args)

            rallies = sr.cluster_rallies(
                hit_events=hit_events,
                max_gap_seconds=float(args.max_hit_gap_seconds),
                min_hits=int(args.min_hits_per_rally),
                min_duration=float(args.min_rally_duration),
            )
            video_duration = float(sh.get_video_duration_seconds(video_path))
            rallies = apply_clip_padding(
                rallies=rallies,
                video_duration=video_duration,
                pre_pad_seconds=float(args.pre_pad_seconds),
                post_pad_seconds=float(args.post_pad_seconds),
            )
            payload = make_payload(
                video_path=video_path,
                rallies=rallies,
                hit_events_count=len(hit_events),
                video_duration=video_duration,
                args=args,
            )
            json_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            if args.save_rallies_csv:
                sr.save_rallies_csv(rallies, csv_path, decimals=int(args.round_decimals))
            if args.save_hit_events_csv:
                save_hit_events_csv(hit_events, hit_csv_path)

            elapsed = time.time() - t0
            print(
                f"    saved {json_path.name} | hits={len(hit_events)} rallies={len(rallies)} "
                f"elapsed={elapsed:.1f}s"
            )
            records.append(
                {
                    "video": str(video_path),
                    "status": "ok",
                    "output_json": str(json_path),
                    "num_hit_events": len(hit_events),
                    "num_rallies": len(rallies),
                    "elapsed_sec": round(elapsed, 3),
                    "error": "",
                }
            )
        except Exception as exc:
            elapsed = time.time() - t0
            print(f"    failed: {exc}")
            records.append(
                {
                    "video": str(video_path),
                    "status": "failed",
                    "output_json": str(json_path),
                    "num_hit_events": None,
                    "num_rallies": None,
                    "elapsed_sec": round(elapsed, 3),
                    "error": str(exc),
                }
            )

    total_elapsed = time.time() - run_start
    ok_count = sum(1 for r in records if r["status"] == "ok")
    fail_count = sum(1 for r in records if r["status"] == "failed")
    skip_count = sum(1 for r in records if r["status"] == "skipped_exists")

    summary = {
        "video_dir": str(video_dir),
        "output_dir": str(output_dir),
        "num_videos": len(videos),
        "ok": ok_count,
        "failed": fail_count,
        "skipped_exists": skip_count,
        "elapsed_sec": round(total_elapsed, 3),
        "records": records,
    }

    summary_path = output_dir / args.summary_json
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"[Done] ok={ok_count} failed={fail_count} skipped={skip_count} "
        f"elapsed={total_elapsed:.1f}s"
    )
    print(f"[Summary] {summary_path}")


if __name__ == "__main__":
    main()








import argparse
import random
from pathlib import Path

import pandas as pd
import torch
import torchaudio
import torchaudio.functional as F


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a binary pickleball hit dataset from hit timestamps."
    )
    parser.add_argument(
        "--audio-dir",
        required=True,
        help="Directory containing source audio files listed in hits.csv.",
    )
    parser.add_argument(
        "--hits-csv",
        required=True,
        help="CSV file with at least: audio_file,hit_time_sec.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for clips and manifest.csv.",
    )
    parser.add_argument(
        "--group-column",
        default="audio_file",
        help="Column used for split grouping to avoid leakage (default: audio_file).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate for generated clips.",
    )
    parser.add_argument(
        "--clip-seconds",
        type=float,
        default=1.0,
        help="Output clip length in seconds.",
    )
    parser.add_argument(
        "--hit-pre-seconds",
        type=float,
        default=0.2,
        help="Positive clip starts this many seconds before hit_time_sec.",
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=2.0,
        help="Number of negatives per positive, per source audio.",
    )
    parser.add_argument(
        "--negative-margin-seconds",
        type=float,
        default=0.6,
        help="Minimum distance between negative clips and positive windows.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=9)
    return parser.parse_args()


def sanitize_id(raw):
    normalized = str(raw).replace("\\", "/")
    return normalized.rsplit(".", 1)[0].replace("/", "__")


def clip_window(start, clip_seconds, duration):
    if duration <= clip_seconds:
        return 0.0, duration
    max_start = max(duration - clip_seconds, 0.0)
    clamped_start = min(max(start, 0.0), max_start)
    return clamped_start, clamped_start + clip_seconds


def intersects(a, b):
    return a[0] < b[1] and b[0] < a[1]


def merge_intervals(intervals):
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    for current in sorted_intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1]:
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            merged.append(current)
    return merged


def make_fixed_clip(waveform, sample_rate, start_sec, clip_seconds):
    clip_samples = int(round(clip_seconds * sample_rate))
    start_idx = int(round(start_sec * sample_rate))
    end_idx = start_idx + clip_samples

    start_idx = max(start_idx, 0)
    clip = waveform[:, start_idx : min(end_idx, waveform.shape[1])]

    if clip.shape[1] < clip_samples:
        pad = torch.zeros(
            (waveform.shape[0], clip_samples - clip.shape[1]), dtype=waveform.dtype
        )
        clip = torch.cat([clip, pad], dim=1)
    elif clip.shape[1] > clip_samples:
        clip = clip[:, :clip_samples]
    return clip


def assign_group_splits(groups, val_ratio, test_ratio, rng):
    groups = list(dict.fromkeys(groups))
    rng.shuffle(groups)
    num_groups = len(groups)
    if num_groups == 0:
        return {}
    if num_groups < 3:
        return {group: "train" for group in groups}

    num_test = max(1, int(round(num_groups * test_ratio)))
    num_val = max(1, int(round(num_groups * val_ratio)))

    while num_test + num_val > num_groups - 1:
        if num_val >= num_test and num_val > 1:
            num_val -= 1
        elif num_test > 1:
            num_test -= 1
        else:
            break

    test_groups = set(groups[:num_test])
    val_groups = set(groups[num_test : num_test + num_val])
    mapping = {}
    for group in groups:
        if group in test_groups:
            mapping[group] = "test"
        elif group in val_groups:
            mapping[group] = "val"
        else:
            mapping[group] = "train"
    return mapping


def sample_negative_windows(
    duration,
    clip_seconds,
    num_windows,
    protected_intervals,
    rng,
):
    if num_windows <= 0:
        return []

    if duration <= clip_seconds:
        short_interval = (0.0, duration)
        for protected in protected_intervals:
            if intersects(short_interval, protected):
                return []
        return [short_interval]

    max_start = duration - clip_seconds
    windows = []
    max_attempts = max(200, num_windows * 200)
    attempts = 0

    while len(windows) < num_windows and attempts < max_attempts:
        attempts += 1
        start = rng.uniform(0.0, max_start)
        candidate = (start, start + clip_seconds)
        if any(intersects(candidate, interval) for interval in protected_intervals):
            continue
        if any(intersects(candidate, interval) for interval in windows):
            continue
        windows.append(candidate)

    return windows


def load_waveform(audio_path, sample_rate):
    try:
        waveform, original_sr = torchaudio.load(str(audio_path))
    except RuntimeError as exc:
        if "Couldn't find appropriate backend" in str(exc):
            raise RuntimeError(
                "No torchaudio backend is available. Install soundfile "
                "(pip install soundfile) and retry."
            ) from exc
        raise
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if original_sr != sample_rate:
        waveform = F.resample(waveform, original_sr, sample_rate)
    return waveform


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    audio_dir = Path(args.audio_dir)
    hits_csv = Path(args.hits_csv)
    output_dir = Path(args.output_dir)

    output_hit_dir = output_dir / "clips" / "hit"
    output_non_hit_dir = output_dir / "clips" / "non_hit"
    output_hit_dir.mkdir(parents=True, exist_ok=True)
    output_non_hit_dir.mkdir(parents=True, exist_ok=True)

    annotations = pd.read_csv(hits_csv)
    required_columns = {"audio_file", "hit_time_sec"}
    missing_columns = required_columns - set(annotations.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in hits CSV: {missing_columns}")

    annotations["audio_file"] = annotations["audio_file"].astype(str)
    annotations["hit_time_sec"] = annotations["hit_time_sec"].astype(float)

    group_column = args.group_column
    if group_column not in annotations.columns:
        group_column = "audio_file"

    audio_meta = annotations[["audio_file", group_column]].drop_duplicates("audio_file")
    group_to_split = assign_group_splits(
        audio_meta[group_column].tolist(),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        rng=rng,
    )
    audio_to_split = {
        row["audio_file"]: group_to_split[row[group_column]]
        for _, row in audio_meta.iterrows()
    }

    manifest_rows = []
    hit_count = 0
    non_hit_count = 0

    grouped = annotations.groupby("audio_file", sort=True)
    for audio_file, hits_df in grouped:
        audio_path = audio_dir / audio_file
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file from hits CSV not found: {audio_path}")

        waveform = load_waveform(audio_path, args.sample_rate)
        duration = waveform.shape[1] / float(args.sample_rate)
        split = audio_to_split[audio_file]
        group_id = str(hits_df.iloc[0][group_column])

        hit_windows = []
        hit_times = sorted(hits_df["hit_time_sec"].tolist())
        for hit_time in hit_times:
            start, end = clip_window(
                start=hit_time - args.hit_pre_seconds,
                clip_seconds=args.clip_seconds,
                duration=duration,
            )
            hit_windows.append((start, end, hit_time))

        source_id = sanitize_id(audio_file)
        for idx, (start, end, hit_time) in enumerate(hit_windows):
            clip = make_fixed_clip(
                waveform=waveform,
                sample_rate=args.sample_rate,
                start_sec=start,
                clip_seconds=args.clip_seconds,
            )
            clip_name = f"{source_id}_hit_{idx:05d}.wav"
            clip_rel_path = Path("clips") / "hit" / clip_name
            torchaudio.save(str(output_dir / clip_rel_path), clip, args.sample_rate)
            manifest_rows.append(
                {
                    "clip_path": clip_rel_path.as_posix(),
                    "label": 1,
                    "split": split,
                    "source_audio": audio_file,
                    "group_id": group_id,
                    "start_sec": round(start, 6),
                    "end_sec": round(end, 6),
                    "hit_time_sec": round(hit_time, 6),
                }
            )
            hit_count += 1

        protected = []
        for start, end, _ in hit_windows:
            protected_start = max(0.0, start - args.negative_margin_seconds)
            protected_end = min(duration, end + args.negative_margin_seconds)
            protected.append((protected_start, protected_end))
        protected = merge_intervals(protected)

        target_non_hits = int(round(len(hit_windows) * args.negative_ratio))
        non_hit_windows = sample_negative_windows(
            duration=duration,
            clip_seconds=args.clip_seconds,
            num_windows=target_non_hits,
            protected_intervals=protected,
            rng=rng,
        )

        for idx, (start, end) in enumerate(non_hit_windows):
            clip = make_fixed_clip(
                waveform=waveform,
                sample_rate=args.sample_rate,
                start_sec=start,
                clip_seconds=args.clip_seconds,
            )
            clip_name = f"{source_id}_non_hit_{idx:05d}.wav"
            clip_rel_path = Path("clips") / "non_hit" / clip_name
            torchaudio.save(str(output_dir / clip_rel_path), clip, args.sample_rate)
            manifest_rows.append(
                {
                    "clip_path": clip_rel_path.as_posix(),
                    "label": 0,
                    "split": split,
                    "source_audio": audio_file,
                    "group_id": group_id,
                    "start_sec": round(start, 6),
                    "end_sec": round(end, 6),
                    "hit_time_sec": "",
                }
            )
            non_hit_count += 1

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = output_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    split_summary = manifest.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(f"Saved manifest: {manifest_path}")
    print(f"Saved hit clips: {hit_count}")
    print(f"Saved non_hit clips: {non_hit_count}")
    print("Split summary (columns: label 0=non_hit, 1=hit):")
    print(split_summary)


if __name__ == "__main__":
    main()

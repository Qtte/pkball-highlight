import argparse
import csv
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio


AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".au", ".snd"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract 1-second candidate clips around short-time energy peaks "
            "for manual hit/noise labeling."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input media file or directory (mp4/wav/etc).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output dataset directory. Creates candidates/hit/noise folders.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan input directory for media files.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate for analysis and output clips.",
    )
    parser.add_argument(
        "--pre-seconds",
        type=float,
        default=0.5,
        help="Clip starts this many seconds before detected peak.",
    )
    parser.add_argument(
        "--post-seconds",
        type=float,
        default=0.5,
        help="Clip ends this many seconds after detected peak.",
    )
    parser.add_argument(
        "--frame-ms",
        type=float,
        default=8.0,
        help="Frame size for short-time analysis in milliseconds.",
    )
    parser.add_argument(
        "--hop-ms",
        type=float,
        default=4.0,
        help="Hop size for short-time analysis in milliseconds.",
    )
    parser.add_argument(
        "--highpass-hz",
        type=float,
        default=1800.0,
        help="High-pass cutoff before energy detection. Set 0 to disable.",
    )
    parser.add_argument(
        "--score-mode",
        choices=["energy", "onset", "hybrid"],
        default="hybrid",
        help="Scoring strategy for candidate peaks.",
    )
    parser.add_argument(
        "--local-median-ms",
        type=float,
        default=300.0,
        help="Window size for local energy baseline (milliseconds).",
    )
    parser.add_argument(
        "--energy-weight",
        type=float,
        default=1.0,
        help="Weight of relative-energy component in hybrid mode.",
    )
    parser.add_argument(
        "--onset-weight",
        type=float,
        default=2.5,
        help="Weight of onset component in hybrid mode.",
    )
    parser.add_argument(
        "--threshold-quantile",
        type=float,
        default=0.997,
        help="Quantile threshold for peak candidate selection.",
    )
    parser.add_argument(
        "--min-gap-seconds",
        type=float,
        default=0.2,
        help="Minimum gap between selected peaks in seconds.",
    )
    parser.add_argument(
        "--max-clips-per-file",
        type=int,
        default=600,
        help="Maximum extracted clips per source file.",
    )
    parser.add_argument(
        "--max-region-ms",
        type=float,
        default=120.0,
        help=(
            "Reject threshold regions longer than this duration (milliseconds). "
            "Set <= 0 to disable."
        ),
    )
    return parser.parse_args()


def safe_audio_load(path):
    try:
        return torchaudio.load(str(path))
    except RuntimeError as exc:
        if "Couldn't find appropriate backend" in str(exc):
            raise RuntimeError(
                "No torchaudio backend is available. Install soundfile "
                "(pip install soundfile) and retry."
            ) from exc
        raise


def safe_audio_save(path, waveform, sample_rate):
    try:
        torchaudio.save(str(path), waveform, sample_rate)
    except RuntimeError as exc:
        if "Couldn't find appropriate backend" in str(exc):
            raise RuntimeError(
                "No torchaudio backend is available. Install soundfile "
                "(pip install soundfile) and retry."
            ) from exc
        raise


def sanitize_source_id(path):
    text = str(path).replace("\\", "/")
    if "." in text:
        text = text.rsplit(".", 1)[0]
    return text.replace("/", "__")


def gather_inputs(input_path, recursive):
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    files = []
    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    for file in iterator:
        if not file.is_file():
            continue
        suffix = file.suffix.lower()
        if suffix in AUDIO_EXTENSIONS or suffix in VIDEO_EXTENSIONS:
            files.append(file)
    return sorted(files)


def decode_to_wav(input_file, sample_rate, temp_dir):
    suffix = input_file.suffix.lower()
    if suffix == ".wav":
        return input_file

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg was not found in PATH. Install ffmpeg or provide .wav input files."
        )

    digest = hashlib.md5(str(input_file).encode("utf-8")).hexdigest()[:8]
    output_wav = Path(temp_dir) / f"{input_file.stem}_{digest}.wav"
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_file),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-vn",
        str(output_wav),
    ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed to decode: {input_file}") from exc
    return output_wav


def ensure_mono_resampled(waveform, original_sr, target_sr):
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if original_sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, original_sr, target_sr)
    return waveform


def compute_short_time_energy(waveform_1d, frame_length, hop_length):
    if waveform_1d.numel() < frame_length:
        pad = frame_length - waveform_1d.numel()
        waveform_1d = F.pad(waveform_1d, (0, pad))

    remainder = (waveform_1d.numel() - frame_length) % hop_length
    if remainder != 0:
        waveform_1d = F.pad(waveform_1d, (0, hop_length - remainder))

    frames = waveform_1d.unfold(0, frame_length, hop_length)
    return (frames * frames).mean(dim=1)


def moving_median_1d(signal, window_size):
    if window_size <= 1:
        return signal
    if window_size % 2 == 0:
        window_size += 1
    pad = window_size // 2
    left = signal[0:1].repeat(pad)
    right = signal[-1:].repeat(pad)
    padded = torch.cat([left, signal, right], dim=0)
    windows = padded.unfold(0, window_size, 1)
    return windows.median(dim=1).values


def compute_peak_score(
    energy,
    hop_ms,
    mode,
    local_median_ms,
    energy_weight,
    onset_weight,
):
    eps = 1e-12
    log_energy = torch.log10(energy + eps)

    baseline_window = max(3, int(round(local_median_ms / hop_ms)))
    baseline = moving_median_1d(log_energy, baseline_window)
    relative_energy = (log_energy - baseline).clamp(min=0.0)

    onset = torch.zeros_like(log_energy)
    if log_energy.numel() > 1:
        onset[1:] = (log_energy[1:] - log_energy[:-1]).clamp(min=0.0)

    if mode == "energy":
        score = relative_energy
    elif mode == "onset":
        score = onset
    else:
        score = energy_weight * relative_energy + onset_weight * onset

    return score, log_energy, onset, baseline


def peak_indices_from_score(
    score,
    threshold,
    min_gap_frames,
    max_peaks,
    max_region_frames,
):
    above = score >= threshold
    candidates = []
    idx = 0
    num_frames = int(score.shape[0])

    while idx < num_frames:
        if not bool(above[idx]):
            idx += 1
            continue
        start = idx
        while idx < num_frames and bool(above[idx]):
            idx += 1
        end = idx

        if max_region_frames > 0 and (end - start) > max_region_frames:
            continue

        peak_local = int(torch.argmax(score[start:end]).item())
        candidates.append(start + peak_local)

    candidates = sorted(candidates, key=lambda i: float(score[i]), reverse=True)

    selected = []
    for candidate in candidates:
        if all(abs(candidate - existing) >= min_gap_frames for existing in selected):
            selected.append(candidate)
            if len(selected) >= max_peaks:
                break
    selected.sort()
    return selected


def extract_fixed_clip(waveform_1d, sample_rate, start_sec, clip_sec):
    clip_samples = int(round(clip_sec * sample_rate))
    start_idx = int(round(start_sec * sample_rate))
    end_idx = start_idx + clip_samples

    pad_left = max(0, -start_idx)
    pad_right = max(0, end_idx - waveform_1d.numel())
    read_start = max(start_idx, 0)
    read_end = min(end_idx, waveform_1d.numel())

    clip = waveform_1d[read_start:read_end]
    if pad_left > 0 or pad_right > 0:
        clip = F.pad(clip, (pad_left, pad_right))

    if clip.numel() < clip_samples:
        clip = F.pad(clip, (0, clip_samples - clip.numel()))
    elif clip.numel() > clip_samples:
        clip = clip[:clip_samples]

    return clip.unsqueeze(0)


def main():
    args = parse_args()
    if args.pre_seconds <= 0 or args.post_seconds <= 0:
        raise ValueError("pre-seconds and post-seconds must be > 0")
    if not (0 < args.threshold_quantile < 1):
        raise ValueError("threshold-quantile must be in (0, 1)")
    if args.max_clips_per_file <= 0:
        raise ValueError("max-clips-per-file must be > 0")
    if args.local_median_ms <= 0:
        raise ValueError("local-median-ms must be > 0")
    if args.energy_weight < 0 or args.onset_weight < 0:
        raise ValueError("energy-weight and onset-weight must be >= 0")

    frame_length = max(1, int(round(args.sample_rate * (args.frame_ms / 1000.0))))
    hop_length = max(1, int(round(args.sample_rate * (args.hop_ms / 1000.0))))
    min_gap_frames = max(1, int(round(args.min_gap_seconds * args.sample_rate / hop_length)))
    max_region_frames = (
        int(round(args.max_region_ms * args.sample_rate / 1000.0 / hop_length))
        if args.max_region_ms > 0
        else 0
    )
    clip_sec = args.pre_seconds + args.post_seconds

    output_dir = Path(args.output_dir)
    candidates_dir = output_dir / "candidates"
    hit_dir = output_dir / "hit"
    noise_dir = output_dir / "noise"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    hit_dir.mkdir(parents=True, exist_ok=True)
    noise_dir.mkdir(parents=True, exist_ok=True)

    source_files = gather_inputs(args.input, args.recursive)
    if not source_files:
        raise RuntimeError("No supported media files found in input path.")

    metadata_path = output_dir / "candidates.csv"
    rows = []
    total_clips = 0

    temp_dir = Path(tempfile.mkdtemp(prefix="peak_extract_"))
    try:
        for source_file in source_files:
            decode_path = decode_to_wav(source_file, args.sample_rate, temp_dir)
            waveform, original_sr = safe_audio_load(decode_path)
            waveform = ensure_mono_resampled(waveform, original_sr, args.sample_rate)
            waveform_1d = waveform.squeeze(0)

            if args.highpass_hz > 0:
                waveform_1d = torchaudio.functional.highpass_biquad(
                    waveform_1d.unsqueeze(0),
                    sample_rate=args.sample_rate,
                    cutoff_freq=args.highpass_hz,
                ).squeeze(0)

            energy = compute_short_time_energy(waveform_1d, frame_length, hop_length)
            score, log_energy, onset, baseline = compute_peak_score(
                energy=energy,
                hop_ms=args.hop_ms,
                mode=args.score_mode,
                local_median_ms=args.local_median_ms,
                energy_weight=args.energy_weight,
                onset_weight=args.onset_weight,
            )

            positive_scores = score[score > 0]
            if positive_scores.numel() == 0:
                print(f"{source_file} -> extracted 0 candidate clips (no positive score)")
                continue

            threshold = torch.quantile(positive_scores, args.threshold_quantile)
            peaks = peak_indices_from_score(
                score=score,
                threshold=threshold,
                min_gap_frames=min_gap_frames,
                max_peaks=args.max_clips_per_file,
                max_region_frames=max_region_frames,
            )

            source_id = sanitize_source_id(source_file)
            for idx, peak_frame in enumerate(peaks):
                peak_time_sec = (peak_frame * hop_length) / float(args.sample_rate)
                start_sec = peak_time_sec - args.pre_seconds
                end_sec = peak_time_sec + args.post_seconds
                clip = extract_fixed_clip(
                    waveform_1d=waveform_1d,
                    sample_rate=args.sample_rate,
                    start_sec=start_sec,
                    clip_sec=clip_sec,
                )

                peak_ms = int(round(peak_time_sec * 1000.0))
                clip_name = f"{source_id}__{idx:05d}__{peak_ms:09d}.wav"
                clip_rel = Path("candidates") / clip_name
                clip_abs = output_dir / clip_rel
                safe_audio_save(clip_abs, clip, args.sample_rate)

                rows.append(
                    {
                        "clip_path": clip_rel.as_posix(),
                        "source_path": str(source_file),
                        "peak_time_sec": f"{peak_time_sec:.6f}",
                        "start_sec": f"{start_sec:.6f}",
                        "end_sec": f"{end_sec:.6f}",
                        "peak_energy": f"{float(energy[peak_frame]):.8f}",
                        "peak_log_energy": f"{float(log_energy[peak_frame]):.8f}",
                        "peak_onset": f"{float(onset[peak_frame]):.8f}",
                        "peak_baseline": f"{float(baseline[peak_frame]):.8f}",
                        "peak_score": f"{float(score[peak_frame]):.8f}",
                        "threshold_score": f"{float(threshold):.8f}",
                        "score_mode": args.score_mode,
                    }
                )
            total_clips += len(peaks)
            print(f"{source_file} -> extracted {len(peaks)} candidate clips")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    with metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "clip_path",
                "source_path",
                "peak_time_sec",
                "start_sec",
                "end_sec",
                "peak_energy",
                "peak_log_energy",
                "peak_onset",
                "peak_baseline",
                "peak_score",
                "threshold_score",
                "score_mode",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved candidates: {total_clips}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Manual labeling folders ready: {hit_dir} and {noise_dir}")


if __name__ == "__main__":
    main()

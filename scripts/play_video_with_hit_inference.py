import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.params as params
from src.feature_extraction import WaveformToMelSpec
from src.model import YAMNet


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Play video and overlay real-time hit/noise prediction from audio "
            "using a trained binary YAMNet model."
        )
    )
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument(
        "--checkpoint",
        default="hit_ckpt_transfer_from50_20260324_e10.pt",
        help="Path to trained binary checkpoint (.pt).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="Hit probability threshold.",
    )
    parser.add_argument(
        "--auto-threshold",
        action="store_true",
        help=(
            "Automatically relax threshold when it is too high for current video "
            "distribution (prevents all-NOISE output)."
        ),
    )
    parser.add_argument(
        "--no-auto-threshold",
        action="store_false",
        dest="auto_threshold",
        help="Disable auto threshold adjustment.",
    )
    parser.set_defaults(auto_threshold=True)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Patch batch size during offline inference.",
    )
    parser.add_argument(
        "--patch-hop-seconds",
        type=float,
        default=0.12,
        help="Patch hop size for inference timeline (smaller = higher recall, slower).",
    )
    parser.add_argument(
        "--expand-seconds",
        type=float,
        default=0.24,
        help=(
            "Temporal max-expansion on hit probability timeline to reduce near-miss "
            "errors (seconds). 0 disables."
        ),
    )
    parser.add_argument(
        "--highpass-hz",
        type=float,
        default=0.0,
        help="Optional high-pass filter cutoff before inference. 0 disables it.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force inference on CPU.",
    )
    parser.add_argument(
        "--v3-backbone",
        action="store_true",
        help="Use MobileNetV3 backbone (must match checkpoint).",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable audio playback.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without OpenCV display window (debug mode).",
    )
    parser.add_argument(
        "--max-play-seconds",
        type=float,
        default=None,
        help="Optional max playback duration in seconds.",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Start playback from this position (seconds).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Print top-K most likely hit windows before playback.",
    )
    parser.add_argument(
        "--candidate-boost",
        action="store_true",
        help=(
            "Enable onset-peak candidate rescoring and boost local timeline "
            "probabilities (improves short impulse recall)."
        ),
    )
    parser.add_argument(
        "--no-candidate-boost",
        action="store_false",
        dest="candidate_boost",
        help="Disable candidate rescoring boost.",
    )
    parser.set_defaults(candidate_boost=True)
    parser.add_argument(
        "--candidate-quantile",
        type=float,
        default=0.999,
        help="Initial quantile threshold for candidate peak extraction.",
    )
    parser.add_argument(
        "--candidate-min-quantile",
        type=float,
        default=0.975,
        help="Lower bound when auto-relaxing candidate quantile.",
    )
    parser.add_argument(
        "--candidate-min-gap-seconds",
        type=float,
        default=0.08,
        help="Minimum gap between selected candidate peaks.",
    )
    parser.add_argument(
        "--candidate-radius-seconds",
        type=float,
        default=0.30,
        help=(
            "Timeline boost radius around candidate peaks (seconds). "
            "Use 0 to disable expansion."
        ),
    )
    parser.add_argument(
        "--candidate-max-peaks",
        type=int,
        default=300,
        help="Maximum number of candidate peaks to rescore.",
    )
    parser.add_argument(
        "--candidate-score-mode",
        choices=["onset", "energy", "hybrid"],
        default="hybrid",
        help="Peak scoring mode for candidate extraction.",
    )
    parser.add_argument(
        "--candidate-energy-weight",
        type=float,
        default=1.0,
        help="Relative-energy weight in hybrid candidate score.",
    )
    parser.add_argument(
        "--candidate-onset-weight",
        type=float,
        default=2.5,
        help="Onset weight in hybrid candidate score.",
    )
    parser.add_argument(
        "--candidate-max-region-ms",
        type=float,
        default=200.0,
        help="Reject candidate regions longer than this duration. <=0 disables.",
    )
    parser.add_argument(
        "--candidate-auto-relax",
        action="store_true",
        help="Auto-relax candidate quantile if peak count is too low.",
    )
    parser.add_argument(
        "--no-candidate-auto-relax",
        action="store_false",
        dest="candidate_auto_relax",
        help="Disable auto-relax for candidate quantile.",
    )
    parser.set_defaults(candidate_auto_relax=True)
    parser.add_argument(
        "--candidate-min-peaks",
        type=int,
        default=48,
        help="Target minimum candidate peak count when auto-relaxing quantile.",
    )
    parser.add_argument(
        "--candidate-offset-seconds",
        type=float,
        default=0.18,
        help=(
            "Multi-offset rescoring around each candidate center. "
            "0 disables offset rescoring."
        ),
    )
    parser.add_argument(
        "--candidate-highpass-hz",
        type=float,
        default=2200.0,
        help=(
            "Optional high-pass filter only for candidate peak detection/rescoring. "
            "Set 0 to disable."
        ),
    )
    return parser.parse_args()


def load_checkpoint_state(path):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload and isinstance(
        payload["state_dict"], dict
    ):
        return payload["state_dict"]
    if isinstance(payload, dict):
        return payload
    raise ValueError(f"Unsupported checkpoint format: {path}")


def load_binary_model(checkpoint_path, use_v3, device):
    model = YAMNet(v3=use_v3, num_classes=2)
    state_dict = load_checkpoint_state(checkpoint_path)

    model_state = model.state_dict()
    compatible = {}
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible[key] = value

    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(
        f"[Model] Loaded {len(compatible)} tensors | "
        f"missing={len(missing)} | unexpected={len(unexpected)}"
    )
    model.to(device)
    model.eval()
    return model


def extract_audio_with_ffmpeg(video_path):
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "torchaudio failed to load video audio and ffmpeg is not available."
        )

    tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_file.close()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(params.SAMPLE_RATE),
        tmp_file.name,
    ]
    subprocess.run(cmd, check=True)
    wav, sr = torchaudio.load(tmp_file.name)
    os.remove(tmp_file.name)
    return wav, sr


def load_audio_from_video(video_path):
    try:
        return torchaudio.load(video_path)
    except Exception:
        print("[Audio] torchaudio direct load failed, fallback to ffmpeg extract.")
        return extract_audio_with_ffmpeg(video_path)


def build_timeline(model, waveform_transform, wav, sr, device, batch_size):
    with torch.no_grad():
        wav = wav.to(device)
        sr_tensor = torch.tensor(sr, device=device)
        mel, _ = waveform_transform(wav, sr_tensor)
        if mel.numel() == 0:
            raise RuntimeError("No mel patches generated from audio.")

        num_patches = mel.shape[0]
        hit_probs = []
        for idx in range(0, num_patches, batch_size):
            batch = mel[idx : idx + batch_size]
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)[:, 1]
            hit_probs.append(probs.cpu().numpy())

    hit_probs = np.concatenate(hit_probs, axis=0)
    patch_centers = (
        np.arange(len(hit_probs), dtype=np.float32) * params.PATCH_HOP_LENGTH
        + params.PATCH_WINDOW_LENGTH / 2.0
    )
    return patch_centers, hit_probs


def hit_prob_at_time(patch_times, hit_probs, t_sec):
    idx = np.searchsorted(patch_times, t_sec, side="left")
    if idx <= 0:
        return float(hit_probs[0])
    if idx >= len(hit_probs):
        return float(hit_probs[-1])
    left_idx = idx - 1
    right_idx = idx
    left_gap = abs(t_sec - patch_times[left_idx])
    right_gap = abs(t_sec - patch_times[right_idx])
    return float(hit_probs[left_idx] if left_gap <= right_gap else hit_probs[right_idx])


def temporal_max_expand(hit_probs, hop_seconds, expand_seconds):
    if expand_seconds <= 0:
        return hit_probs
    radius = int(round(expand_seconds / max(hop_seconds, 1e-6)))
    if radius <= 0:
        return hit_probs
    expanded = np.empty_like(hit_probs)
    for idx in range(len(hit_probs)):
        left = max(0, idx - radius)
        right = min(len(hit_probs), idx + radius + 1)
        expanded[idx] = np.max(hit_probs[left:right])
    return expanded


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


def peak_indices_from_score(score, threshold, min_gap_frames, max_peaks, max_region_frames):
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


def compute_peak_score(
    energy,
    hop_ms,
    mode,
    local_median_ms=300.0,
    energy_weight=1.0,
    onset_weight=2.5,
):
    eps = 1e-12
    log_energy = torch.log10(energy + eps)
    baseline_window = max(3, int(round(local_median_ms / hop_ms)))
    baseline = moving_median_1d(log_energy, baseline_window)
    relative_energy = (log_energy - baseline).clamp(min=0.0)

    onset = torch.zeros_like(log_energy)
    if log_energy.numel() > 1:
        onset[1:] = (log_energy[1:] - log_energy[:-1]).clamp(min=0.0)

    if mode == "onset":
        score = onset
    elif mode == "energy":
        score = relative_energy
    else:
        score = energy_weight * relative_energy + onset_weight * onset

    return score, onset, relative_energy


def detect_peak_candidates(
    waveform_1d,
    sample_rate,
    threshold_quantile,
    min_quantile,
    min_gap_seconds,
    max_peaks,
    mode,
    auto_relax,
    min_target_peaks,
    energy_weight,
    onset_weight,
    frame_ms=8.0,
    hop_ms=4.0,
    local_median_ms=300.0,
    max_region_ms=200.0,
):
    frame_length = max(1, int(round(sample_rate * (frame_ms / 1000.0))))
    hop_length = max(1, int(round(sample_rate * (hop_ms / 1000.0))))
    min_gap_frames = max(1, int(round(min_gap_seconds * sample_rate / hop_length)))
    max_region_frames = (
        int(round(max_region_ms * sample_rate / 1000.0 / hop_length))
        if max_region_ms > 0
        else 0
    )

    energy = compute_short_time_energy(waveform_1d, frame_length, hop_length)
    if energy.numel() == 0:
        return (
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            0.0,
            float(threshold_quantile),
        )

    score, _, _ = compute_peak_score(
        energy=energy,
        hop_ms=hop_ms,
        mode=mode,
        local_median_ms=local_median_ms,
        energy_weight=energy_weight,
        onset_weight=onset_weight,
    )
    positive_scores = score[score > 0]
    if positive_scores.numel() == 0:
        return (
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            0.0,
            float(threshold_quantile),
        )

    quantile_candidates = [float(threshold_quantile)]
    if auto_relax:
        probe_quantiles = [
            float(threshold_quantile) - 0.001,
            float(threshold_quantile) - 0.003,
            float(threshold_quantile) - 0.005,
            float(threshold_quantile) - 0.01,
            float(threshold_quantile) - 0.02,
            float(threshold_quantile) - 0.03,
            float(threshold_quantile) - 0.05,
            float(min_quantile),
        ]
        for q in probe_quantiles:
            q = max(float(min_quantile), min(0.9999, float(q)))
            if q not in quantile_candidates:
                quantile_candidates.append(q)

    selected_peaks = []
    selected_threshold = 0.0
    selected_quantile = float(threshold_quantile)
    for q in quantile_candidates:
        threshold = float(torch.quantile(positive_scores, q).item())
        peaks = peak_indices_from_score(
            score=score,
            threshold=threshold,
            min_gap_frames=min_gap_frames,
            max_peaks=max_peaks,
            max_region_frames=max_region_frames,
        )
        selected_peaks = peaks
        selected_threshold = threshold
        selected_quantile = q
        if (not auto_relax) or len(peaks) >= int(min_target_peaks):
            break

    if not selected_peaks:
        return (
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            selected_threshold,
            selected_quantile,
        )

    peak_times = np.array(
        [
            (peak_frame * hop_length) / float(sample_rate)
            for peak_frame in selected_peaks
        ],
        dtype=np.float32,
    )
    peak_scores = np.array([float(score[idx]) for idx in selected_peaks], dtype=np.float32)
    return peak_times, peak_scores, selected_threshold, selected_quantile


def extract_fixed_clip(waveform_1d, sample_rate, center_sec, clip_sec):
    clip_samples = int(round(clip_sec * sample_rate))
    start_idx = int(round((center_sec - clip_sec / 2.0) * sample_rate))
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


def score_candidate_clips(
    model,
    waveform_transform,
    waveform_1d,
    sample_rate,
    candidate_times,
    device,
    batch_size,
    clip_sec,
    offset_seconds=0.12,
):
    if len(candidate_times) == 0:
        return np.array([], dtype=np.float32)

    candidate_centers = []
    for t_sec in candidate_times:
        base = float(t_sec)
        if offset_seconds > 0:
            candidate_centers.extend([base - offset_seconds, base, base + offset_seconds])
        else:
            candidate_centers.append(base)

    sr_tensor = torch.tensor(sample_rate, device=device)
    all_patches = []
    offsets = [0]
    with torch.no_grad():
        for center_sec in candidate_centers:
            clip_wav = extract_fixed_clip(
                waveform_1d=waveform_1d,
                sample_rate=sample_rate,
                center_sec=center_sec,
                clip_sec=clip_sec,
            ).to(device)
            mel, _ = waveform_transform(clip_wav, sr_tensor)
            all_patches.append(mel)
            offsets.append(offsets[-1] + int(mel.shape[0]))

        if not all_patches:
            return np.array([], dtype=np.float32)

        merged = torch.cat(all_patches, dim=0)
        patch_probs = []
        for idx in range(0, merged.shape[0], batch_size):
            logits = model(merged[idx : idx + batch_size])
            probs = torch.softmax(logits, dim=1)[:, 1]
            patch_probs.append(probs.cpu().numpy())

    patch_probs = np.concatenate(patch_probs, axis=0) if patch_probs else np.array([])
    if patch_probs.size == 0:
        return np.zeros((len(candidate_times),), dtype=np.float32)

    center_probs = np.zeros((len(candidate_centers),), dtype=np.float32)
    for i in range(len(candidate_centers)):
        left = offsets[i]
        right = offsets[i + 1]
        if right <= left:
            center_probs[i] = 0.0
        else:
            center_probs[i] = float(np.max(patch_probs[left:right]))

    if offset_seconds <= 0:
        return center_probs

    clip_probs = np.zeros((len(candidate_times),), dtype=np.float32)
    for i in range(len(candidate_times)):
        left = i * 3
        right = left + 3
        clip_probs[i] = float(np.max(center_probs[left:right]))
    return clip_probs


def apply_candidate_boost(
    patch_times,
    hit_probs,
    candidate_times,
    candidate_probs,
    radius_seconds,
):
    if radius_seconds <= 0 or len(candidate_times) == 0:
        return hit_probs
    boosted = hit_probs.copy()
    for t_sec, p_hit in zip(candidate_times, candidate_probs):
        left = np.searchsorted(patch_times, float(t_sec - radius_seconds), side="left")
        right = np.searchsorted(
            patch_times, float(t_sec + radius_seconds), side="right"
        )
        if left < right:
            boosted[left:right] = np.maximum(boosted[left:right], float(p_hit))
    return boosted


def merge_candidate_sets(candidate_sets, merge_gap_seconds, max_peaks):
    merged = []
    for source_name, times, scores in candidate_sets:
        for t_sec, score in zip(times.tolist(), scores.tolist()):
            merged.append((float(t_sec), float(score), source_name))

    if not merged:
        return (
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            [],
        )

    merged.sort(key=lambda x: x[1], reverse=True)
    selected = []
    for t_sec, score, source_name in merged:
        if all(abs(t_sec - existing[0]) >= merge_gap_seconds for existing in selected):
            selected.append((t_sec, score, source_name))
            if len(selected) >= max_peaks:
                break

    selected.sort(key=lambda x: x[0])
    times = np.array([row[0] for row in selected], dtype=np.float32)
    scores = np.array([row[1] for row in selected], dtype=np.float32)
    sources = [row[2] for row in selected]
    return times, scores, sources


def draw_overlay(frame, t_sec, prob, threshold):
    label = "HIT" if prob >= threshold else "NOISE"
    color = (0, 0, 255) if label == "HIT" else (0, 200, 0)
    h, w = frame.shape[:2]

    cv2.putText(
        frame,
        f"{label}  p_hit={prob:.3f}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"t={t_sec:.2f}s  threshold={threshold:.2f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    bar_x, bar_y = 20, h - 40
    bar_w, bar_h = max(w - 40, 100), 20
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
    fill_w = int(np.clip(prob, 0.0, 1.0) * bar_w)
    cv2.rectangle(
        frame,
        (bar_x, bar_y),
        (bar_x + fill_w, bar_y + bar_h),
        color,
        -1,
    )


def spawn_audio_player(video_path, start_seconds=0.0):
    ffplay_bin = shutil.which("ffplay")
    if ffplay_bin is None:
        print("[Audio] ffplay not found, continue without audio.")
        return None
    cmd = [ffplay_bin, "-nodisp", "-autoexit", "-loglevel", "error"]
    if start_seconds > 0:
        cmd.extend(["-ss", f"{start_seconds:.3f}"])
    cmd.extend(["-i", video_path])
    return subprocess.Popen(cmd)


def run_playback(
    video_path,
    patch_times,
    hit_probs,
    threshold,
    play_audio,
    headless,
    start_seconds=0.0,
    max_play_seconds=None,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    if start_seconds > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000.0)

    audio_proc = (
        spawn_audio_player(video_path, start_seconds=start_seconds) if play_audio else None
    )
    wall_start = None
    video_start_t = None
    last_print_t = -1e9

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            video_t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if video_start_t is None:
                video_start_t = video_t
                wall_start = time.perf_counter()

            video_elapsed = max(0.0, video_t - video_start_t)
            if max_play_seconds is not None and video_elapsed >= max_play_seconds:
                break

            # Sync display to video timestamps to avoid speed drift from unreliable FPS metadata.
            target_elapsed = video_elapsed
            current_elapsed = time.perf_counter() - wall_start
            wait_sec = target_elapsed - current_elapsed
            if wait_sec > 0:
                time.sleep(min(wait_sec, 0.05))

            p_hit = hit_prob_at_time(patch_times, hit_probs, video_t)
            label = "HIT" if p_hit >= threshold else "NOISE"

            if headless:
                if (video_t - last_print_t) >= 0.5:
                    print(f"t={video_t:7.2f}s | p_hit={p_hit:.3f} | {label}")
                    last_print_t = video_t
            else:
                draw_overlay(frame, video_t, p_hit, threshold)
                cv2.imshow("Hit Detector Playback (press q to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()
        if audio_proc is not None and audio_proc.poll() is None:
            audio_proc.terminate()
            try:
                audio_proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                audio_proc.kill()


def main():
    args = parse_args()
    video_path = Path(args.video)
    ckpt_path = Path(args.checkpoint)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(
        "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[Device] {device}")
    print("[Stage] Loading model...")
    model = load_binary_model(
        checkpoint_path=str(ckpt_path),
        use_v3=args.v3_backbone,
        device=device,
    )

    print("[Stage] Loading audio from video...")
    wav, sr = load_audio_from_video(str(video_path))
    print(f"[Audio] waveform={tuple(wav.shape)} sr={sr}")
    wav_raw = wav
    wav_infer = wav_raw
    if args.highpass_hz > 0:
        print(f"[Audio] Applying high-pass filter at {args.highpass_hz:.1f} Hz")
        wav_infer = torchaudio.functional.highpass_biquad(
            wav_infer,
            sample_rate=sr,
            cutoff_freq=args.highpass_hz,
        )

    print("[Stage] Running offline audio inference...")
    if args.patch_hop_seconds <= 0:
        raise ValueError("--patch-hop-seconds must be > 0")
    if args.candidate_quantile <= 0 or args.candidate_quantile >= 1:
        raise ValueError("--candidate-quantile must be in (0, 1)")
    if args.candidate_min_quantile <= 0 or args.candidate_min_quantile >= 1:
        raise ValueError("--candidate-min-quantile must be in (0, 1)")
    if args.candidate_min_quantile > args.candidate_quantile:
        raise ValueError("--candidate-min-quantile must be <= --candidate-quantile")
    if args.candidate_min_gap_seconds <= 0:
        raise ValueError("--candidate-min-gap-seconds must be > 0")
    if args.candidate_max_peaks <= 0:
        raise ValueError("--candidate-max-peaks must be > 0")
    if args.candidate_radius_seconds < 0:
        raise ValueError("--candidate-radius-seconds must be >= 0")
    if args.candidate_highpass_hz < 0:
        raise ValueError("--candidate-highpass-hz must be >= 0")
    if args.candidate_energy_weight < 0 or args.candidate_onset_weight < 0:
        raise ValueError("--candidate-energy-weight and --candidate-onset-weight must be >= 0")
    if args.candidate_min_peaks <= 0:
        raise ValueError("--candidate-min-peaks must be > 0")
    if args.candidate_offset_seconds < 0:
        raise ValueError("--candidate-offset-seconds must be >= 0")
    params.PATCH_HOP_LENGTH = float(args.patch_hop_seconds)
    print(
        f"[InferenceConfig] patch_window={params.PATCH_WINDOW_LENGTH:.2f}s "
        f"patch_hop={params.PATCH_HOP_LENGTH:.2f}s expand={args.expand_seconds:.2f}s"
    )
    waveform_transform = WaveformToMelSpec(device)
    patch_times, hit_probs = build_timeline(
        model=model,
        waveform_transform=waveform_transform,
        wav=wav_infer,
        sr=sr,
        device=device,
        batch_size=args.batch_size,
    )
    hit_probs_raw = hit_probs.copy()
    hit_probs = temporal_max_expand(
        hit_probs=hit_probs,
        hop_seconds=params.PATCH_HOP_LENGTH,
        expand_seconds=args.expand_seconds,
    )
    if args.candidate_boost:
        candidate_streams = [("base", wav_infer.mean(dim=0).detach().cpu())]
        if args.candidate_highpass_hz > 0:
            print(
                "[Candidate] Applying candidate-only high-pass filter at "
                f"{args.candidate_highpass_hz:.1f} Hz"
            )
            candidate_wav_hp = torchaudio.functional.highpass_biquad(
                wav_raw,
                sample_rate=sr,
                cutoff_freq=args.candidate_highpass_hz,
            )
            candidate_streams.append(
                (
                    f"hp{int(round(args.candidate_highpass_hz))}",
                    candidate_wav_hp.mean(dim=0).detach().cpu(),
                )
            )

        candidate_sets = []
        for source_name, waveform_1d in candidate_streams:
            (
                source_times,
                source_scores,
                source_threshold,
                source_quantile,
            ) = detect_peak_candidates(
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
                f"[Candidate:{source_name}] mode={args.candidate_score_mode} "
                f"quantile={source_quantile:.4f} threshold={source_threshold:.6f} "
                f"peaks={len(source_times)}"
            )
            if len(source_times) > 0:
                candidate_sets.append((source_name, source_times, source_scores))

        merge_gap = max(0.03, float(args.candidate_min_gap_seconds) * 0.75)
        merged_times, merged_scores, merged_sources = merge_candidate_sets(
            candidate_sets=candidate_sets,
            merge_gap_seconds=merge_gap,
            max_peaks=int(args.candidate_max_peaks),
        )
        print(
            f"[Candidate] merged_peaks={len(merged_times)} merge_gap={merge_gap:.3f}s"
        )

        if len(merged_times) > 0:
            rescored = []
            for source_name, waveform_1d in candidate_streams:
                source_probs = score_candidate_clips(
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
                rescored.append((source_name, source_probs))
                print(
                    f"[CandidateScore:{source_name}] p_hit(min/mean/max)="
                    f"({source_probs.min():.3f}/{source_probs.mean():.3f}/{source_probs.max():.3f})"
                )

            prob_matrix = np.stack([item[1] for item in rescored], axis=0)
            best_stream_idx = np.argmax(prob_matrix, axis=0)
            candidate_probs = np.max(prob_matrix, axis=0)

            before_max = float(hit_probs.max())
            hit_probs = apply_candidate_boost(
                patch_times=patch_times,
                hit_probs=hit_probs,
                candidate_times=merged_times,
                candidate_probs=candidate_probs,
                radius_seconds=float(args.candidate_radius_seconds),
            )
            after_max = float(hit_probs.max())
            print(
                f"[Candidate] fused_p_hit(min/mean/max)=({candidate_probs.min():.3f}/"
                f"{candidate_probs.mean():.3f}/{candidate_probs.max():.3f}) "
                f"offset={args.candidate_offset_seconds:.3f}s "
                f"boost_radius={args.candidate_radius_seconds:.2f}s "
                f"timeline_max={before_max:.3f}->{after_max:.3f}"
            )
            top_n = min(10, len(merged_times))
            top_idx = np.argsort(candidate_probs)[-top_n:][::-1]
            print("[Candidate] Top fused peaks (time_sec, p_hit, peak_score, source):")
            for idx in top_idx:
                stream_name = rescored[int(best_stream_idx[idx])][0]
                print(
                    f"  - {merged_times[idx]:7.3f}s | {candidate_probs[idx]:.3f} "
                    f"| score={merged_scores[idx]:.6f} | peak={merged_sources[idx]} "
                    f"| score_stream={stream_name}"
                )
        else:
            print(
                "[Candidate] No peaks selected. Keeping base timeline "
                "(consider lower --candidate-quantile / --candidate-min-quantile)."
            )
    else:
        print("[Candidate] Candidate boost disabled.")
    q95 = float(np.quantile(hit_probs, 0.95))
    q99 = float(np.quantile(hit_probs, 0.99))
    print(
        f"[Inference] patches={len(hit_probs)} "
        f"p_hit(min/mean/max)=({hit_probs.min():.3f}/{hit_probs.mean():.3f}/{hit_probs.max():.3f})"
    )
    print(
        f"[Inference] raw_p_hit(min/mean/max)=({hit_probs_raw.min():.3f}/"
        f"{hit_probs_raw.mean():.3f}/{hit_probs_raw.max():.3f})"
    )
    print(f"[Inference] p_hit(q95/q99)=({q95:.3f}/{q99:.3f})")
    effective_threshold = float(args.threshold)
    if args.threshold > float(hit_probs.max()):
        print(
            "[Warning] threshold is higher than all predicted probabilities. "
            "Result will be all NOISE."
        )
        if args.auto_threshold:
            auto_th = max(0.01, min(float(hit_probs.max()) * 0.9, q95))
            effective_threshold = auto_th
            print(
                f"[AutoThreshold] Adjusted threshold: {args.threshold:.3f} -> "
                f"{effective_threshold:.3f}"
            )
    elif args.threshold > q99:
        print(
            "[Warning] threshold is above p99. HIT events may be extremely sparse."
        )
        if args.auto_threshold:
            auto_th = max(0.01, q95)
            effective_threshold = min(effective_threshold, auto_th)
            print(
                f"[AutoThreshold] Relaxed threshold: {args.threshold:.3f} -> "
                f"{effective_threshold:.3f}"
            )
    else:
        print(f"[Threshold] Using threshold={effective_threshold:.3f}")

    above_count = int((hit_probs >= effective_threshold).sum())
    print(
        f"[Inference] windows_above_threshold={above_count}/{len(hit_probs)} "
        f"(threshold={effective_threshold:.3f})"
    )
    if args.top_k > 0:
        top_k = min(args.top_k, len(hit_probs))
        top_idx = np.argsort(hit_probs)[-top_k:][::-1]
        print("[Inference] Top hit candidates (time_sec, p_hit):")
        for idx in top_idx:
            print(f"  - {patch_times[idx]:7.2f}s | {float(hit_probs[idx]):.3f}")

    print("[Stage] Starting playback...")
    run_playback(
        video_path=str(video_path),
        patch_times=patch_times,
        hit_probs=hit_probs,
        threshold=effective_threshold,
        play_audio=not args.no_audio,
        headless=args.headless,
        start_seconds=max(0.0, args.start_seconds),
        max_play_seconds=args.max_play_seconds,
    )
    print("[Done] Playback finished.")


if __name__ == "__main__":
    main()


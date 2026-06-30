
import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive video round marker. "
            "Play/pause, seek, and mark round start/end timestamps with keyboard."
        )
    )
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument(
        "--seek-seconds",
        type=float,
        default=2.0,
        help="Seek step in seconds for A/D keys.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help=(
            "Output file prefix. "
            "Will save '<prefix>.csv' and '<prefix>.json'. "
            "Default: ./<video_stem>_rounds"
        ),
    )
    parser.add_argument(
        "--window-name",
        default="Round Marker",
        help="OpenCV window title.",
    )
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=1.0,
        help="Initial playback speed. Example: 1.0, 1.5, 2.0.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable audio playback.",
    )
    return parser.parse_args()


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total_ms = int(round(seconds * 1000.0))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def load_frame(cap: cv2.VideoCapture, frame_index: int) -> Tuple[bool, Optional[object], int]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(max(0, frame_index)))
    ok, frame = cap.read()
    if not ok:
        return False, None, frame_index
    actual = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    return True, frame, max(0, actual)


def build_atempo_filter(speed: float) -> str:
    # ffmpeg atempo supports each stage in [0.5, 2.0], so chain filters if needed.
    speed = max(0.25, min(4.0, float(speed)))
    factors: List[float] = []
    current = speed
    while current > 2.0:
        factors.append(2.0)
        current /= 2.0
    while current < 0.5:
        factors.append(0.5)
        current /= 0.5
    factors.append(current)
    return ",".join(f"atempo={x:.6f}" for x in factors)


def save_results(rounds: List[Dict[str, float]], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["round_id", "start_seconds", "end_seconds", "duration_seconds"],
        )
        writer.writeheader()
        for row in rounds:
            writer.writerow(row)

    payload = {"rounds": rounds}
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if args.output_prefix:
        prefix = Path(args.output_prefix)
    else:
        prefix = Path.cwd() / f"{video_path.stem}_rounds"
    csv_path = prefix.with_suffix(".csv")
    json_path = prefix.with_suffix(".json")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-6:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if total_frames > 0 else 0.0
    seek_frames = max(1, int(round(float(args.seek_seconds) * fps)))
    playback_speed = max(0.25, min(4.0, float(args.playback_speed)))
    audio_enabled = not bool(args.no_audio)

    ok, frame, frame_idx = load_frame(cap, 0)
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"Failed to read first frame from video: {video_path}")

    playing = False
    rounds: List[Dict[str, float]] = []
    pending_start: Optional[float] = None
    status_text = "Paused"
    audio_proc: Optional[subprocess.Popen] = None
    frame_advance_accum = 0.0

    def stop_audio() -> None:
        nonlocal audio_proc
        if audio_proc is None:
            return
        if audio_proc.poll() is None:
            audio_proc.terminate()
            try:
                audio_proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                audio_proc.kill()
        audio_proc = None

    def start_audio(start_seconds: float) -> None:
        nonlocal audio_proc, audio_enabled, status_text
        stop_audio()
        if not audio_enabled:
            return
        cmd = [
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-i",
            str(video_path),
            "-vn",
            "-af",
            build_atempo_filter(playback_speed),
        ]
        try:
            audio_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            audio_enabled = False
            audio_proc = None
            status_text = "ffplay not found, audio disabled"

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)

    while True:
        if playing:
            frame_advance_accum += playback_speed
            frames_to_advance = int(frame_advance_accum)
            if frames_to_advance > 0:
                frame_advance_accum -= float(frames_to_advance)
                ok_next = True
                frame_next = None
                for _ in range(frames_to_advance):
                    ok_next, frame_next = cap.read()
                    if not ok_next or frame_next is None:
                        break
                    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if not ok_next or frame_next is None:
                    status_text = "Reached end, paused"
                    playing = False
                    stop_audio()
                    # Reposition on last valid frame for stable display/marking.
                    target = max(0, total_frames - 1)
                    ok2, frame2, idx2 = load_frame(cap, target)
                    if ok2 and frame2 is not None:
                        frame = frame2
                        frame_idx = idx2
                else:
                    frame = frame_next

        current_time = frame_idx / fps
        display = frame.copy()

        lines = [
            f"Time: {format_seconds(current_time)} ({current_time:.3f}s)",
            f"Duration: {format_seconds(duration)} ({duration:.3f}s)",
            f"State: {'Playing' if playing else 'Paused'}",
            f"Speed: {playback_speed:.2f}x",
            f"Audio: {'On' if audio_enabled else 'Off'}",
            f"Rounds: {len(rounds)}",
            f"Pending start: {format_seconds(pending_start) if pending_start is not None else 'None'}",
            (
                "Keys: Space Play/Pause | A Backward | D Forward | "
                "J Start | K End | U Undo | -/+ Speed | M Audio | Q Save+Quit"
            ),
            f"Status: {status_text}",
        ]

        y = 30
        for line in lines:
            cv2.putText(
                display,
                line,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            y += 30

        cv2.imshow(args.window_name, display)
        delay_ms = max(1, int(round(1000.0 / fps))) if playing else 30
        key = cv2.waitKey(delay_ms) & 0xFF

        if key == 0xFF:
            continue

        if key == ord(" ") or key == ord("p"):
            playing = not playing
            if playing:
                frame_advance_accum = 0.0
                start_audio(current_time)
                status_text = "Playing"
            else:
                stop_audio()
                status_text = "Paused"
            continue

        if key == ord("a"):
            target = max(0, frame_idx - seek_frames)
            ok_seek, frame_seek, idx_seek = load_frame(cap, target)
            if ok_seek and frame_seek is not None:
                frame = frame_seek
                frame_idx = idx_seek
                frame_advance_accum = 0.0
                status_text = f"Seek backward to {format_seconds(frame_idx / fps)}"
            else:
                status_text = "Seek backward failed"
            stop_audio()
            playing = False
            continue

        if key == ord("d"):
            if total_frames > 0:
                target = min(total_frames - 1, frame_idx + seek_frames)
            else:
                target = frame_idx + seek_frames
            ok_seek, frame_seek, idx_seek = load_frame(cap, target)
            if ok_seek and frame_seek is not None:
                frame = frame_seek
                frame_idx = idx_seek
                frame_advance_accum = 0.0
                status_text = f"Seek forward to {format_seconds(frame_idx / fps)}"
            else:
                status_text = "Seek forward failed"
            stop_audio()
            playing = False
            continue

        if key == ord("j"):
            pending_start = current_time
            status_text = f"Marked START at {format_seconds(pending_start)}"
            continue

        if key == ord("k"):
            if pending_start is None:
                status_text = "No start time. Press J first."
                continue
            end_time = current_time
            if end_time <= pending_start:
                status_text = "End must be later than start."
                continue
            row = {
                "round_id": len(rounds) + 1,
                "start_seconds": round(float(pending_start), 3),
                "end_seconds": round(float(end_time), 3),
                "duration_seconds": round(float(end_time - pending_start), 3),
            }
            rounds.append(row)
            status_text = (
                f"Round {row['round_id']} saved: "
                f"{format_seconds(row['start_seconds'])} -> {format_seconds(row['end_seconds'])}"
            )
            pending_start = None
            continue

        if key == ord("u"):
            if rounds:
                removed = rounds.pop()
                status_text = (
                    f"Undo round {removed['round_id']}: "
                    f"{format_seconds(removed['start_seconds'])} -> {format_seconds(removed['end_seconds'])}"
                )
            else:
                status_text = "No round to undo."
            continue

        if key == ord("-") or key == ord("_"):
            old_speed = playback_speed
            playback_speed = max(0.25, round(playback_speed - 0.1, 2))
            if abs(playback_speed - old_speed) > 1e-9:
                if playing:
                    start_audio(current_time)
                status_text = f"Speed set to {playback_speed:.2f}x"
            continue

        if key == ord("=") or key == ord("+"):
            old_speed = playback_speed
            playback_speed = min(4.0, round(playback_speed + 0.1, 2))
            if abs(playback_speed - old_speed) > 1e-9:
                if playing:
                    start_audio(current_time)
                status_text = f"Speed set to {playback_speed:.2f}x"
            continue

        if key == ord("m"):
            audio_enabled = not audio_enabled
            if not audio_enabled:
                stop_audio()
                status_text = "Audio disabled"
            else:
                if playing:
                    start_audio(current_time)
                status_text = "Audio enabled"
            continue

        if key == ord("q") or key == 27:
            break

    stop_audio()
    cap.release()
    cv2.destroyAllWindows()
    save_results(rounds, csv_path, json_path)
    print(f"[INFO] Saved {len(rounds)} rounds")
    print(f"[INFO] CSV : {csv_path}")
    print(f"[INFO] JSON: {json_path}")


if __name__ == "__main__":
    main()



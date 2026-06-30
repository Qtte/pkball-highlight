#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2


DEFAULT_METADATA = {
    "source": "bilibili",
    "url": "https://www.bilibili.com/video/xxxxx",
    "court_type": "indoor",
}

DEFAULT_HOMOGRAPHY = {
    "pixel_points": [[120, 85], [1380, 85], [1380, 890], [120, 890]],
    "court_points": [[0.0, 0.0], [6.1, 0.0], [6.1, 13.41], [0.0, 13.41]],
    "note": "TL, TR, BR, BL order, unit: meters",
}

DEFAULT_INTENSITY = {
    "fast_exchange": False,
    "kitchen_approach": False,
    "wide_movement": False,
    "momentum_shift": False,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert match_rounds/*.json into template-format JSON files.")
    p.add_argument("--rounds-dir", default="match_rounds")
    p.add_argument("--output-dir", default="highlight_dataset3")
    p.add_argument("--video-dir", default="mp4")
    p.add_argument(
        "--matches",
        nargs="+",
        required=True,
        help="Match ids like: match_13 match_14 ...",
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def to_float(raw: Any, default: float = 0.0) -> float:
    try:
        return float(raw)
    except Exception:
        return float(default)


def load_rounds(rounds_json: Path) -> List[Dict[str, Any]]:
    payload = json.loads(rounds_json.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict) and isinstance(payload.get("rounds"), list):
        return [x for x in payload["rounds"] if isinstance(x, dict)]
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    raise ValueError(f"unsupported rounds json structure: {rounds_json}")


def read_video_meta(video_path: Path) -> Tuple[int, str]:
    if not video_path.exists():
        return 30, "1920x1080"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 30, "1920x1080"
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 0:
        fps = 30.0
    if w <= 0 or h <= 0:
        return int(round(fps)), "1920x1080"
    return int(round(fps)), f"{w}x{h}"


def make_rally(match_id: str, idx: int, row: Dict[str, Any]) -> Dict[str, Any]:
    start_t = to_float(row.get("start_seconds", row.get("start_time", row.get("start", 0.0))), 0.0)
    end_t = to_float(row.get("end_seconds", row.get("end_time", row.get("end", start_t))), start_t)
    if end_t < start_t:
        end_t = start_t
    return {
        "rally_id": f"{match_id}_r{idx:03d}",
        "start_time": round(start_t, 3),
        "end_time": round(end_t, 3),
        "hit_timestamps": [],
        "camera_cut": {"occurred": False},
        "termination": "unknown",
        "intensity": dict(DEFAULT_INTENSITY),
        "intensity_score": 0,
        "highlight_label": 1,
        "hard_case": False,
        "notes": "",
    }


def main() -> None:
    args = parse_args()
    rounds_dir = Path(args.rounds_dir)
    out_dir = Path(args.output_dir)
    video_dir = Path(args.video_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    created: List[Path] = []
    skipped: List[Tuple[str, str]] = []

    for mid in args.matches:
        match_id = str(mid).strip()
        if not match_id.startswith("match_"):
            match_id = f"match_{match_id}"

        in_path = rounds_dir / f"{match_id}_rounds.json"
        if not in_path.exists():
            skipped.append((match_id, f"missing rounds json: {in_path}"))
            continue

        out_path = out_dir / f"{match_id}_template.json"
        if out_path.exists() and not bool(args.overwrite):
            skipped.append((match_id, f"exists (use --overwrite): {out_path}"))
            continue

        rounds = load_rounds(in_path)
        fps, resolution = read_video_meta(video_dir / f"{match_id}.mp4")

        payload = {
            "match_id": match_id,
            "metadata": {
                **DEFAULT_METADATA,
                "fps": int(fps),
                "resolution": resolution,
            },
            "homography": dict(DEFAULT_HOMOGRAPHY),
            "rallies": [make_rally(match_id, i, row) for i, row in enumerate(rounds, start=1)],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        created.append(out_path.resolve())

    print(f"created={len(created)}")
    for p in created:
        print(f"[Created] {p}")
    if skipped:
        print(f"skipped={len(skipped)}")
        for mid, why in skipped:
            print(f"[Skip] {mid}: {why}")


if __name__ == "__main__":
    main()

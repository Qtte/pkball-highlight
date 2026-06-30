#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "End-to-end pipeline: video -> ByteTrack+RTMPose trajectories -> roundreset near/far "
            "-> player_tracks visualization."
        )
    )
    p.add_argument("--video", required=True, help="Input video path.")
    p.add_argument("--template-json", required=True, help="Template json with homography.")
    p.add_argument("--output-dir", default="trajectory2d_outputs", help="Output directory.")
    p.add_argument("--output-stem", default="", help="Output stem. Default: video stem.")

    p.add_argument(
        "--input-trajectory-json",
        default="",
        help="Optional existing trajectory json. If provided, extraction step is skipped.",
    )

    p.add_argument("--rounds-json", default="", help="Rounds json with start/end times.")
    p.add_argument(
        "--round-durations",
        default="",
        help="Comma-separated round durations for concat video, e.g. 3.7,8.4,8.4",
    )
    p.add_argument(
        "--rounds-dir",
        default="./match_rounds",
        help="Directory containing <match_id>_rounds.json for auto round loading.",
    )
    p.add_argument(
        "--match-id",
        default="",
        help="Optional match id override (e.g. match_01). If empty, infer from video name.",
    )

    p.add_argument("--yolo-weights", default="./weights/yolov8n.pt")
    p.add_argument("--pose-config", default="./weights/mmpose/rtmpose-s_8xb256-420e_coco-256x192.py")
    p.add_argument(
        "--pose-checkpoint",
        default="./weights/mmpose/rtmpose-s_simcc-coco_pt-aic-coco_420e-256x192-8edcf0d7_20230127.pth",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tracker-yaml", default="bytetrack.yaml")
    p.add_argument("--det-conf", type=float, default=0.15)
    p.add_argument("--det-iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--frame-step", type=int, default=1)
    p.add_argument("--footpoint-mode", choices=["bbox", "ankle"], default="bbox")
    p.add_argument("--smooth-window", type=int, default=5)

    p.add_argument("--court-margin-meters", type=float, default=3.0)
    p.add_argument("--scene-margin-meters", type=float, default=3.5)
    p.add_argument("--main-view-score-thr", type=float, default=0.45)
    p.add_argument("--role-net-margin-meters", type=float, default=1.0)
    p.add_argument("--max-gap-frames", type=int, default=12)
    p.add_argument("--max-edge-fill-frames", type=int, default=120)

    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--duration-sec", type=float, default=0.0)
    p.add_argument("--trail-length", type=int, default=120)
    p.add_argument("--line-thickness", type=int, default=2)
    p.add_argument("--reset-gap-frames", type=int, default=12)

    p.add_argument("--id-debug-seconds", type=float, default=30.0)
    p.add_argument("--skip-id-debug", action="store_true")
    return p.parse_args()


def run_cmd(cmd: List[str], cwd: Path) -> None:
    print("[Run]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def infer_match_id(name: str) -> Optional[str]:
    m = re.search(r"(match_\d+)", str(name), flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return None


def resolve_template_path(
    template_arg: str,
    video: Path,
    repo_root: Path,
    match_id_hint: str = "",
) -> Path:
    """
    Resolve template json path with fallback for naming variants:
    - match_xx_template.json
    - match_xx.template.json
    """
    raw = Path(str(template_arg))
    direct = (repo_root / raw).resolve() if not raw.is_absolute() else raw
    if direct.exists():
        return direct

    candidates: List[Path] = []
    # Same parent naming variant swap: *_template.json <-> *.template.json
    stem = raw.stem
    if stem.endswith("_template"):
        alt_stem = stem[: -len("_template")] + ".template"
        candidates.append(direct.with_name(alt_stem + raw.suffix))
    elif stem.endswith(".template"):
        alt_stem = stem[: -len(".template")] + "_template"
        candidates.append(direct.with_name(alt_stem + raw.suffix))

    # Match-id based fallback in repo root and highlight_dataset
    mid = str(match_id_hint or "").strip().lower()
    if not mid:
        inferred = infer_match_id(video.stem)
        if inferred:
            mid = inferred
    if mid:
        candidates.extend(
            [
                (repo_root / f"{mid}_template.json").resolve(),
                (repo_root / f"{mid}.template.json").resolve(),
                (repo_root / "highlight_dataset" / f"{mid}_template.json").resolve(),
                (repo_root / "highlight_dataset" / f"{mid}.template.json").resolve(),
            ]
        )

    seen = set()
    uniq: List[Path] = []
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)

    for c in uniq:
        if c.exists():
            print(f"[Template] fallback -> {c}")
            return c

    tried = "\n  - " + "\n  - ".join(str(x) for x in [direct] + uniq)
    raise FileNotFoundError(
        "template json not found. tried paths:" + tried
    )


def is_concat_round_video(video_stem: str) -> bool:
    s = str(video_stem).lower()
    return ("_rounds_" in s) and ("concat" in s)


def get_video_duration_seconds(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0:
        fps = 30.0
    return float(frames / max(fps, 1e-6))


def extract_round_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ["rounds", "rallies", "items", "data"]:
            v = payload.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    raise ValueError("unsupported rounds json format")


def load_round_durations_from_json(rounds_json: Path) -> List[float]:
    if not rounds_json.exists():
        raise FileNotFoundError(f"rounds json not found: {rounds_json}")
    # Accept both plain UTF-8 and UTF-8 with BOM.
    payload = json.loads(rounds_json.read_text(encoding="utf-8-sig"))
    rows = extract_round_list(payload)

    durations: List[float] = []
    for row in rows:
        dur = row.get("duration_seconds", None)
        if dur is None:
            s = row.get("start_seconds", row.get("start_time", row.get("start", None)))
            e = row.get("end_seconds", row.get("end_time", row.get("end", None)))
            if s is None or e is None:
                continue
            dur = float(e) - float(s)
        d = float(dur)
        if d > 0:
            durations.append(d)
    return durations


def durations_to_arg(durations: List[float]) -> str:
    return ",".join(f"{float(d):.6f}".rstrip("0").rstrip(".") for d in durations if float(d) > 0)


def truncate_durations_to_video(durations: List[float], video_duration: float) -> List[float]:
    out: List[float] = []
    acc = 0.0
    tol = 0.25
    for d in durations:
        dd = float(d)
        if dd <= 0:
            continue
        if acc + dd <= float(video_duration) + tol:
            out.append(dd)
            acc += dd
        else:
            break
    if not out and durations:
        # Keep at least one duration to avoid empty schedule on very short test clips.
        out.append(float(max(0.1, min(float(durations[0]), float(video_duration)))))
    return out


def resolve_round_spec(
    args: argparse.Namespace,
    video: Path,
    repo_root: Path,
) -> Dict[str, Optional[str]]:
    # explicit durations has highest priority
    raw_durations = str(args.round_durations or "").strip()
    if raw_durations:
        return {"mode": "durations", "value": raw_durations, "source": "cli --round-durations"}

    explicit_rounds = str(args.rounds_json or "").strip()
    rounds_path: Optional[Path] = None
    source = ""
    if explicit_rounds:
        rounds_path = (repo_root / explicit_rounds).resolve() if not Path(explicit_rounds).is_absolute() else Path(explicit_rounds)
        source = "cli --rounds-json"
    else:
        match_id = str(args.match_id or "").strip().lower()
        if not match_id:
            inferred = infer_match_id(video.stem)
            if not inferred:
                raise ValueError(
                    "failed to infer match_id from video name; please pass --match-id or --rounds-json/--round-durations"
                )
            match_id = inferred
        rounds_dir = (repo_root / str(args.rounds_dir)).resolve() if not Path(str(args.rounds_dir)).is_absolute() else Path(str(args.rounds_dir))
        rounds_path = rounds_dir / f"{match_id}_rounds.json"
        source = f"auto {rounds_path}"

    assert rounds_path is not None
    if not rounds_path.exists():
        raise FileNotFoundError(f"rounds json not found: {rounds_path}")

    # For concat round videos, use durations derived from rounds json and truncate to clip length.
    if is_concat_round_video(video.stem):
        durations = load_round_durations_from_json(rounds_path)
        if not durations:
            raise ValueError(f"no valid durations found in rounds json: {rounds_path}")
        video_dur = get_video_duration_seconds(video)
        picked = truncate_durations_to_video(durations, video_dur)
        if not picked:
            raise ValueError(f"failed to derive durations for video: {video}")
        return {
            "mode": "durations",
            "value": durations_to_arg(picked),
            "source": f"{source} -> derived durations ({len(picked)} rounds)",
        }

    # For non-concat videos, keep original absolute times.
    return {"mode": "rounds_json", "value": str(rounds_path), "source": source}


def build_player_tracks_only(roundreset_json: Path, output_json: Path) -> None:
    payload = json.loads(roundreset_json.read_text(encoding="utf-8"))
    near = payload.get("player_tracks", {}).get("near", [])
    far = payload.get("player_tracks", {}).get("far", [])

    out = {
        "pipeline": payload.get("pipeline"),
        "tracking_mode": payload.get("tracking_mode"),
        "tracking_params": payload.get("tracking_params"),
        "footpoint_definition": payload.get("footpoint_definition"),
        "footpoint_stats": payload.get("footpoint_stats"),
        "coordinate_system": payload.get("coordinate_system"),
        "video": payload.get("video"),
        "fps": payload.get("fps"),
        "image_width": payload.get("image_width"),
        "image_height": payload.get("image_height"),
        "total_frames": payload.get("total_frames"),
        "smooth_window": payload.get("smooth_window"),
        "court_width": payload.get("court_width"),
        "court_length": payload.get("court_length"),
        "src_points": payload.get("src_points"),
        "dst_points": payload.get("dst_points"),
        "recommended_player_track_ids": [10001, 10002],
        "trajectories": [
            {"track_id": 10001, "frames": near},
            {"track_id": 10002, "frames": far},
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    video = (repo_root / args.video).resolve() if not Path(args.video).is_absolute() else Path(args.video)
    template = resolve_template_path(
        template_arg=str(args.template_json),
        video=video,
        repo_root=repo_root,
        match_id_hint=str(args.match_id or ""),
    )
    out_dir = (repo_root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = args.output_stem.strip() if args.output_stem.strip() else video.stem

    raw_json = out_dir / f"{stem}.trajectory2d.bytetrack.json"
    if args.input_trajectory_json.strip():
        raw_json = (
            (repo_root / args.input_trajectory_json).resolve()
            if not Path(args.input_trajectory_json).is_absolute()
            else Path(args.input_trajectory_json)
        )
    else:
        extract_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "extract_pose2d_trajectories.py"),
            "--video",
            str(video),
            "--output-json",
            str(raw_json),
            "--yolo-weights",
            str(args.yolo_weights),
            "--pose-config",
            str(args.pose_config),
            "--pose-checkpoint",
            str(args.pose_checkpoint),
            "--device",
            str(args.device),
            "--id-assign-mode",
            "bytetrack",
            "--tracker-yaml",
            str(args.tracker_yaml),
            "--det-conf",
            str(float(args.det_conf)),
            "--det-iou",
            str(float(args.det_iou)),
            "--imgsz",
            str(int(args.imgsz)),
            "--frame-step",
            str(int(args.frame_step)),
            "--footpoint-mode",
            str(args.footpoint_mode),
            "--smooth-window",
            str(int(args.smooth_window)),
            "--homography-json",
            str(template),
        ]
        run_cmd(extract_cmd, cwd=repo_root)

    if not raw_json.exists():
        raise FileNotFoundError(f"trajectory json not found: {raw_json}")

    round_spec = resolve_round_spec(args=args, video=video, repo_root=repo_root)
    print(f"[Rounds] mode={round_spec['mode']} source={round_spec['source']}")

    roundreset_json = out_dir / f"{stem}.trajectory2d.bytetrack.roundreset.v3.json"
    roundreset_quality_json = out_dir / f"{stem}.trajectory2d.bytetrack.roundreset.v3.quality.json"

    reset_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "reset_tracks_by_rounds.py"),
        "--input-json",
        str(raw_json),
        "--output-json",
        str(roundreset_json),
        "--quality-json",
        str(roundreset_quality_json),
        "--court-margin-meters",
        str(float(args.court_margin_meters)),
        "--scene-margin-meters",
        str(float(args.scene_margin_meters)),
        "--main-view-score-thr",
        str(float(args.main_view_score_thr)),
        "--role-net-margin-meters",
        str(float(args.role_net_margin_meters)),
        "--max-recommended-tracks",
        "2",
        "--max-gap-frames",
        str(int(args.max_gap_frames)),
        "--max-edge-fill-frames",
        str(int(args.max_edge_fill_frames)),
        "--smooth-window",
        str(int(args.smooth_window)),
        "--export-player-timeline",
    ]
    if round_spec["mode"] == "rounds_json":
        reset_cmd.extend(["--rounds-json", str(round_spec["value"])])
    else:
        reset_cmd.extend(["--round-durations", str(round_spec["value"])])
    run_cmd(reset_cmd, cwd=repo_root)

    player_only_json = out_dir / f"{stem}.player_tracks_only.v3.json"
    build_player_tracks_only(roundreset_json, player_only_json)

    preview_mp4 = out_dir / f"{stem}.player_tracks_preview.v3.reset.mp4"
    court_png = out_dir / f"{stem}.player_tracks_court.v3.reset.png"
    vis_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "visualize_two_tracks.py"),
        "--video",
        str(video),
        "--trajectory-json",
        str(player_only_json),
        "--track-ids",
        "10001,10002",
        "--start-sec",
        str(float(args.start_sec)),
        "--duration-sec",
        str(float(args.duration_sec)),
        "--trail-length",
        str(int(args.trail_length)),
        "--line-thickness",
        str(int(args.line_thickness)),
        "--reset-gap-frames",
        str(int(args.reset_gap_frames)),
        "--reset-on-round-change",
        "--output-video",
        str(preview_mp4),
        "--output-court-png",
        str(court_png),
    ]
    run_cmd(vis_cmd, cwd=repo_root)

    id_debug_mp4 = out_dir / f"{stem}.trajectory2d.bytetrack.id_debug.mp4"
    if not bool(args.skip_id_debug):
        debug_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "visualize_tracking_ids_debug.py"),
            "--video",
            str(video),
            "--trajectory-json",
            str(raw_json),
            "--output-video",
            str(id_debug_mp4),
            "--start-sec",
            str(float(args.start_sec)),
            "--duration-sec",
            str(float(args.id_debug_seconds)),
            "--trail-length",
            str(max(30, int(args.trail_length // 2))),
            "--line-thickness",
            str(int(args.line_thickness)),
        ]
        run_cmd(debug_cmd, cwd=repo_root)

    print("\n[Done]")
    print(f"raw_trajectory_json={raw_json}")
    print(f"roundreset_json={roundreset_json}")
    print(f"roundreset_quality_json={roundreset_quality_json}")
    print(f"player_tracks_only_json={player_only_json}")
    print(f"player_preview_video={preview_mp4}")
    print(f"player_court_png={court_png}")
    if not bool(args.skip_id_debug):
        print(f"id_debug_video={id_debug_mp4}")


if __name__ == "__main__":
    main()

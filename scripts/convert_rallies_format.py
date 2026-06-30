import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert split_rallies output JSON into the target annotation format."
        )
    )
    parser.add_argument(
        "--input-rallies-json",
        required=True,
        help="Input rallies JSON (e.g. *.rallies.json).",
    )
    parser.add_argument(
        "--output-json",
        required=True,
        help="Output JSON path in target format.",
    )
    parser.add_argument(
        "--match-id",
        default=None,
        help=(
            "Match prefix for rally_id, e.g. match_001. "
            "If not set, infer from input filename."
        ),
    )
    parser.add_argument(
        "--trajectory-json",
        default=None,
        help="Optional trajectory JSON for FPS lookup.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Fallback FPS when trajectory JSON is unavailable.",
    )
    parser.add_argument(
        "--id-padding",
        type=int,
        default=3,
        help="Rally id zero padding digits, default 3 -> r001.",
    )
    parser.add_argument(
        "--wrap-key",
        default="",
        help=(
            "Optional wrapper key. "
            "If set to 'rallies', output becomes {'rallies': [...]}."
        ),
    )
    return parser.parse_args()


def _resolve_path(raw_path: str, base_dir: Path) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return p
    p2 = (base_dir / raw_path).resolve()
    if p2.exists():
        return p2
    return None


def infer_fps(
    input_payload: Dict,
    input_json_path: Path,
    explicit_trajectory_json: Optional[str],
    fallback_fps: float,
) -> Tuple[float, Optional[str]]:
    if explicit_trajectory_json:
        tpath = _resolve_path(explicit_trajectory_json, input_json_path.parent)
        if tpath is not None:
            t_payload = json.loads(tpath.read_text(encoding="utf-8"))
            fps = float(t_payload.get("fps", t_payload.get("video_fps", fallback_fps)))
            return fps, str(tpath)

    source_tj = str(input_payload.get("source_trajectory_json") or "")
    if source_tj:
        tpath = _resolve_path(source_tj, input_json_path.parent)
        if tpath is not None:
            t_payload = json.loads(tpath.read_text(encoding="utf-8"))
            fps = float(t_payload.get("fps", t_payload.get("video_fps", fallback_fps)))
            return fps, str(tpath)

    return float(fallback_fps), None


def load_rally_rows(payload) -> List[Dict]:
    if isinstance(payload, dict):
        rows = payload.get("rallies")
        if isinstance(rows, list):
            return rows
    if isinstance(payload, list):
        return payload
    raise ValueError(
        "Unsupported input JSON structure. Expect dict with 'rallies' list or a list of rallies."
    )


def build_target_rows(
    rows: List[Dict],
    match_id: str,
    fps: float,
    id_padding: int,
) -> List[Dict]:
    out: List[Dict] = []
    for idx, row in enumerate(rows, start=1):
        start_time = float(row.get("start_sec", row.get("start_time", 0.0)))
        end_time = float(row.get("end_sec", row.get("end_time", start_time)))
        if end_time < start_time:
            end_time = start_time

        hit_ts = row.get("hit_times", row.get("hit_timestamps", []))
        if not isinstance(hit_ts, list):
            hit_ts = []
        hit_ts = [float(t) for t in hit_ts]

        start_frame = int(round(start_time * fps))
        end_frame = int(round(end_time * fps))
        if end_frame < start_frame:
            end_frame = start_frame

        rid = f"{match_id}_r{idx:0{id_padding}d}"
        out.append(
            {
                "rally_id": rid,
                "start_time": start_time,
                "end_time": end_time,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "hit_timestamps": hit_ts,
                "camera_cut": {"occurred": False},
                "termination": "active_point",
                "intensity": {
                    "fast_exchange": True,
                    "kitchen_approach": True,
                    "wide_movement": False,
                    "momentum_shift": False,
                },
                "intensity_score": 2,
                "highlight_label": 2,
                "hard_case": False,
                "notes": "",
            }
        )
    return out


def main():
    args = parse_args()
    input_path = Path(args.input_rallies_json)
    output_path = Path(args.output_json)
    if not input_path.exists():
        raise FileNotFoundError(f"input JSON not found: {input_path}")
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")
    if args.id_padding <= 0:
        raise ValueError("--id-padding must be > 0")

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    rows = load_rally_rows(payload)

    inferred_match = input_path.stem.replace(".rallies", "")
    match_id = str(args.match_id or inferred_match)
    fps, fps_source = infer_fps(
        input_payload=payload if isinstance(payload, dict) else {},
        input_json_path=input_path,
        explicit_trajectory_json=args.trajectory_json,
        fallback_fps=float(args.fps),
    )

    target_rows = build_target_rows(
        rows=rows,
        match_id=match_id,
        fps=float(fps),
        id_padding=int(args.id_padding),
    )

    output_obj = target_rows
    if args.wrap_key:
        output_obj = {str(args.wrap_key): target_rows}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    fps_from = fps_source if fps_source is not None else f"fallback({args.fps})"
    print(f"[Done] rallies={len(target_rows)} fps={fps:.6f} fps_source={fps_from}")
    print(f"[Output] {output_path}")


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

POINT_LABELS = ["TL", "TR", "BR", "BL"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive homography corner annotation for template JSON files."
    )
    parser.add_argument(
        "--matches",
        default="match_13,match_14,match_16,match_17,match_18,match_19",
        help="Comma-separated match ids. Default is the 7 requested matches.",
    )
    parser.add_argument(
        "--video-dir",
        default="mp4",
        help="Directory containing source videos.",
    )
    parser.add_argument(
        "--template-dir",
        default="highlight_dataset3",
        help="Directory containing <match_id>_template.json files.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=300,
        help="Frame index used for corner picking.",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create .bak copy before overwriting template JSON.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing homography pixel_points without prompt.",
    )
    return parser.parse_args()


def load_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_index = max(0, int(frame_index))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    if (not ok) or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()

    if (not ok) or frame is None:
        raise RuntimeError(f"Failed to read frame from video: {video_path}")
    return frame


def pick_points_interactive(frame: np.ndarray, title: str) -> Optional[List[List[float]]]:
    points: List[Tuple[int, int]] = []
    window_name = f"Homography Annotator - {title}"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def redraw() -> None:
        canvas = frame.copy()
        tip = "Click: TL->TR->BR->BL | u: undo | r: reset | Enter/c: confirm | s: skip | q/Esc: abort"
        cv2.putText(
            canvas,
            tip,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        for i, (x, y) in enumerate(points):
            cv2.circle(canvas, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                canvas,
                f"{i + 1}:{POINT_LABELS[i]}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        if len(points) >= 2:
            poly = np.asarray(points, dtype=np.int32)
            cv2.polylines(canvas, [poly], len(points) == 4, (255, 255, 0), 2)

        cv2.imshow(window_name, canvas)

    def on_mouse(event, x, y, _flags, _userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((int(x), int(y)))
            redraw()

    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            redraw()
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("u"), 8):
                if points:
                    points.pop()
            elif key == ord("r"):
                points.clear()
            elif key in (13, ord("c")):
                if len(points) == 4:
                    return [[float(x), float(y)] for x, y in points]
            elif key == ord("s"):
                return None
            elif key in (ord("q"), 27):
                raise RuntimeError("Annotation aborted by user")
    finally:
        cv2.destroyWindow(window_name)


def ensure_homography_node(payload: Dict) -> Dict:
    homo = payload.get("homography")
    if not isinstance(homo, dict):
        homo = {}
        payload["homography"] = homo

    if "court_points" not in homo:
        homo["court_points"] = [[0.0, 0.0], [6.1, 0.0], [6.1, 13.41], [0.0, 13.41]]
    if "note" not in homo:
        homo["note"] = "TL, TR, BR, BL order, unit: meters"
    return homo


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    video_dir = root / args.video_dir
    template_dir = root / args.template_dir

    matches = [m.strip() for m in args.matches.split(",") if m.strip()]
    if not matches:
        raise ValueError("No matches provided")

    print("[INFO] Matches:", ", ".join(matches))
    print(f"[INFO] Frame index: {args.frame_index}")
    print(f"[INFO] Template dir: {template_dir}")

    for match_id in matches:
        template_path = template_dir / f"{match_id}_template.json"
        video_path = video_dir / f"{match_id}.mp4"

        if not template_path.exists():
            raise FileNotFoundError(f"Template not found: {template_path}")
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        payload = json.loads(template_path.read_text(encoding="utf-8-sig"))
        homo = ensure_homography_node(payload)

        existing_pts = homo.get("pixel_points")
        if existing_pts and not args.force:
            print(f"\n[SKIP] {match_id}: already has pixel_points (use --force to overwrite)")
            continue

        print(f"\n[ANNOTATE] {match_id}")
        frame = load_frame(video_path, args.frame_index)
        points = pick_points_interactive(frame, f"{match_id} | frame={args.frame_index}")

        if points is None:
            print(f"[SKIP] {match_id}: skipped by user")
            continue

        homo["pixel_points"] = points

        if args.backup:
            backup_path = template_path.with_suffix(template_path.suffix + ".bak")
            backup_path.write_text(template_path.read_text(encoding="utf-8-sig"), encoding="utf-8")
            print(f"[BACKUP] {backup_path}")

        template_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {template_path}")
        print(f"[POINTS] {points}")

    print("\n[DONE] Homography annotation flow completed.")


if __name__ == "__main__":
    main()

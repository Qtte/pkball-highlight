import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class DetInstance:
    bbox_xyxy: np.ndarray  # shape=(4,)
    score: float
    track_id: Optional[int] = None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract 2D keypoints and trajectories using YOLOv8n + RTMPose-s. "
            "Tracking mode supports SAT-HMR clean_detections style Hungarian matching "
            "or ByteTrack."
        )
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument(
        "--output-json",
        required=True,
        help="Output trajectory JSON path.",
    )

    parser.add_argument(
        "--yolo-weights",
        default="yolov8n.pt",
        help="YOLOv8n weights path or model name.",
    )
    parser.add_argument(
        "--tracker-yaml",
        default="bytetrack.yaml",
        help="Ultralytics tracker yaml (ByteTrack), used only when --id-assign-mode=bytetrack.",
    )

    parser.add_argument(
        "--id-assign-mode",
        choices=["clean_detection", "bytetrack"],
        default="clean_detection",
        help=(
            "ID assignment strategy. clean_detection: SAT-HMR style (shot-cut reset + "
            "Hungarian matching). bytetrack: Ultralytics ByteTrack."
        ),
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.0008,
        help="Minimum bbox area ratio for clean_detection mode.",
    )
    parser.add_argument(
        "--max-persons",
        type=int,
        default=3,
        help="Maximum persons kept per frame for clean_detection mode.",
    )
    parser.add_argument(
        "--clean-select-mode",
        choices=["balanced_conf", "bottom_score"],
        default="balanced_conf",
        help=(
            "Candidate keep strategy for clean_detection mode. "
            "balanced_conf: confidence-first with upper/lower frame balancing. "
            "bottom_score: legacy bottom-priority sorting."
        ),
    )
    parser.add_argument(
        "--cut-threshold-ratio",
        type=float,
        default=0.10,
        help="Shot-cut threshold ratio (image_height * ratio) for clean_detection mode.",
    )
    parser.add_argument(
        "--max-match-distance-ratio",
        type=float,
        default=0.25,
        help="Max Hungarian match distance ratio for clean_detection mode.",
    )

    parser.add_argument(
        "--pose-config",
        required=True,
        help="RTMPose config file path.",
    )
    parser.add_argument(
        "--pose-checkpoint",
        required=True,
        help="RTMPose checkpoint file path.",
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Inference device, e.g. cuda:0 or cpu.",
    )
    parser.add_argument(
        "--det-conf",
        type=float,
        default=0.25,
        help="YOLO confidence threshold.",
    )
    parser.add_argument(
        "--clean-min-conf",
        type=float,
        default=0.18,
        help="Minimum confidence used by clean_detection filtering.",
    )
    parser.add_argument(
        "--det-iou",
        type=float,
        default=0.5,
        help="YOLO NMS IoU threshold.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="YOLO inference image size.",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame cap for quick debug. <=0 means full video.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Process every N-th frame (>=1).",
    )

    parser.add_argument(
        "--footpoint-mode",
        choices=["ankle", "bbox"],
        default="ankle",
        help="How to build trajectory point from pose/detection.",
    )
    parser.add_argument(
        "--left-ankle-index",
        type=int,
        default=15,
        help="Keypoint index of left ankle (COCO17 default: 15).",
    )
    parser.add_argument(
        "--right-ankle-index",
        type=int,
        default=16,
        help="Keypoint index of right ankle (COCO17 default: 16).",
    )
    parser.add_argument(
        "--ankle-score-thr",
        type=float,
        default=0.2,
        help="Minimum ankle confidence for ankle-based footpoint.",
    )
    parser.add_argument(
        "--strict-ankle-midpoint",
        action="store_true",
        help="Require both ankles to be valid; otherwise skip this detection point.",
    )
    parser.add_argument(
        "--no-strict-ankle-midpoint",
        action="store_false",
        dest="strict_ankle_midpoint",
        help="Allow single-ankle fallback when one ankle is missing.",
    )
    parser.set_defaults(strict_ankle_midpoint=True)

    parser.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Moving-average window for trajectory smoothing (odd preferred).",
    )

    parser.add_argument(
        "--homography-json",
        default=None,
        help=(
            "Optional homography json. Supports either top-level fields "
            "{pixel_points,court_points} or nested under {homography: {...}}."
        ),
    )
    parser.add_argument(
        "--court-width",
        type=float,
        default=6.1,
        help="Court width in meters (used as metadata fallback).",
    )
    parser.add_argument(
        "--court-length",
        type=float,
        default=13.41,
        help="Court length in meters (used as metadata fallback).",
    )

    return parser.parse_args()


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    if window <= 1 or arr.size < 2:
        return arr.copy()

    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if arr.size < w:
        w = int(arr.size) if int(arr.size) % 2 == 1 else max(1, int(arr.size) - 1)
    if w <= 1:
        return arr.copy()

    pad = w // 2
    kernel = np.ones(w, dtype=np.float32) / float(w)
    padded = np.pad(arr, (pad, pad), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed.astype(np.float32)


def ensure_dependencies(id_assign_mode: str):
    missing = []
    try:
        import ultralytics  # noqa: F401
    except Exception:
        missing.append("ultralytics")
    try:
        import mmpose  # noqa: F401
    except Exception:
        missing.append("mmpose")
    try:
        import mmengine  # noqa: F401
    except Exception:
        missing.append("mmengine")

    if id_assign_mode == "clean_detection":
        try:
            from scipy.optimize import linear_sum_assignment  # noqa: F401
        except Exception:
            missing.append("scipy")

    if missing:
        raise RuntimeError(
            "Missing dependencies: "
            + ", ".join(missing)
            + ". Install them before running this script."
        )


def load_homography(
    homography_json: Optional[str],
) -> Tuple[Optional[np.ndarray], Optional[List[List[float]]], Optional[List[List[float]]], float, float]:
    if not homography_json:
        return None, None, None, 6.1, 13.41

    path = Path(homography_json)
    if not path.exists():
        raise FileNotFoundError(f"homography json not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "homography" in payload and isinstance(payload["homography"], dict):
        homo = payload["homography"]
    else:
        homo = payload

    src = homo.get("pixel_points", homo.get("src_points"))
    dst = homo.get("court_points", homo.get("dst_points"))
    if not src or not dst:
        raise ValueError(
            "homography json must provide pixel_points/src_points and court_points/dst_points"
        )

    src_np = np.asarray(src, dtype=np.float32)
    dst_np = np.asarray(dst, dtype=np.float32)
    if src_np.ndim != 2 or dst_np.ndim != 2 or src_np.shape[1] != 2 or dst_np.shape[1] != 2:
        raise ValueError("homography points must be shape (N,2)")
    if src_np.shape[0] != dst_np.shape[0]:
        raise ValueError("pixel/court points count mismatch")
    if src_np.shape[0] < 4:
        raise ValueError("homography requires at least 4 correspondences")

    if src_np.shape[0] == 4:
        H = cv2.getPerspectiveTransform(src_np, dst_np)
    else:
        H, _ = cv2.findHomography(src_np, dst_np, method=0)
        if H is None:
            raise RuntimeError("failed to estimate homography from provided points")
        H = np.asarray(H, dtype=np.float32)

    court_width = float(payload.get("court_width", 6.1))
    court_length = float(payload.get("court_length", 13.41))

    src_list = src_np.tolist()
    dst_list = dst_np.tolist()
    return H, src_list, dst_list, court_width, court_length


def to_world(H: Optional[np.ndarray], pixel_x: float, pixel_y: float) -> Tuple[float, float]:
    if H is None:
        return float(pixel_x), float(pixel_y)

    pt = np.array([[[float(pixel_x), float(pixel_y)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)
    xw = float(out[0, 0, 0])
    yw = float(out[0, 0, 1])
    return xw, yw


def parse_yolo_detections(result, require_track_id: bool) -> List[DetInstance]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    xyxy = getattr(boxes, "xyxy", None)
    conf = getattr(boxes, "conf", None)
    if xyxy is None or conf is None:
        return []

    xyxy_np = xyxy.detach().cpu().numpy()
    conf_np = conf.detach().cpu().numpy()

    cls = getattr(boxes, "cls", None)
    cls_np = cls.detach().cpu().numpy().astype(np.int32) if cls is not None else None

    tid_np = None
    if require_track_id:
        tid = getattr(boxes, "id", None)
        if tid is None:
            return []
        tid_np = tid.detach().cpu().numpy().astype(np.int32)

    out: List[DetInstance] = []
    for i in range(xyxy_np.shape[0]):
        if cls_np is not None and int(cls_np[i]) != 0:
            continue

        track_id = None
        if require_track_id:
            track_id = int(tid_np[i])
            if track_id < 0:
                continue

        out.append(
            DetInstance(
                bbox_xyxy=xyxy_np[i].astype(np.float32),
                score=float(conf_np[i]),
                track_id=track_id,
            )
        )
    return out


def bbox_area(bbox_xyxy: np.ndarray) -> float:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy.tolist()]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def det_center(det: DetInstance) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in det.bbox_xyxy.tolist()]
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)


def det_center_y(det: DetInstance) -> float:
    y1 = float(det.bbox_xyxy[1])
    y2 = float(det.bbox_xyxy[3])
    return float((y1 + y2) * 0.5)


def det_bottom_y(det: DetInstance) -> float:
    return float(det.bbox_xyxy[3])


def select_dets_balanced_conf(
    dets: Sequence[DetInstance],
    max_persons: int,
    img_height: int,
) -> List[DetInstance]:
    top_k = max(1, int(max_persons))
    ranked = sorted(
        list(dets),
        key=lambda d: (float(d.score), bbox_area(d.bbox_xyxy)),
        reverse=True,
    )
    if len(ranked) <= top_k:
        return ranked

    split_y = float(max(1, img_height)) * 0.5
    upper = [d for d in ranked if det_center_y(d) <= split_y]
    lower = [d for d in ranked if det_center_y(d) > split_y]

    if not upper or not lower:
        return ranked[:top_k]

    upper_quota = min(len(upper), (top_k + 1) // 2)
    lower_quota = min(len(lower), top_k - upper_quota)

    selected: List[DetInstance] = []
    selected.extend(upper[:upper_quota])
    selected.extend(lower[:lower_quota])

    selected_ids = {id(d) for d in selected}
    if len(selected) < top_k:
        for det in ranked:
            if id(det) in selected_ids:
                continue
            selected.append(det)
            selected_ids.add(id(det))
            if len(selected) >= top_k:
                break

    selected = sorted(
        selected[:top_k],
        key=lambda d: (float(d.score), bbox_area(d.bbox_xyxy)),
        reverse=True,
    )
    return selected


def filter_person_dets(
    dets: Sequence[DetInstance],
    img_height: int,
    img_width: int,
    min_conf: float,
    min_area_ratio: float,
    max_persons: int,
    select_mode: str,
) -> List[DetInstance]:
    img_area = float(max(1, img_height * img_width))
    min_area = img_area * float(min_area_ratio)

    out = []
    for det in dets:
        if float(det.score) < float(min_conf):
            continue
        if bbox_area(det.bbox_xyxy) < min_area:
            continue
        out.append(det)

    top_k = max(1, int(max_persons))
    if select_mode == "bottom_score":
        out.sort(key=lambda d: (det_bottom_y(d), float(d.score)), reverse=True)
        return out[:top_k]

    return select_dets_balanced_conf(out, max_persons=top_k, img_height=img_height)


def assign_ids_by_y_position(dets: Sequence[DetInstance]) -> List[DetInstance]:
    sorted_dets = sorted(list(dets), key=det_bottom_y)
    for idx, det in enumerate(sorted_dets):
        det.track_id = int(idx)
    return sorted_dets


def build_cost_matrix(current: Sequence[DetInstance], prev: Sequence[DetInstance]) -> np.ndarray:
    n_curr = len(current)
    n_prev = len(prev)
    cost = np.zeros((n_curr, n_prev), dtype=np.float32)
    for i, cur in enumerate(current):
        c0 = det_center(cur)
        for j, prv in enumerate(prev):
            c1 = det_center(prv)
            cost[i, j] = float(np.linalg.norm(c0 - c1))
    return cost


def detect_shot_cut(
    current: Sequence[DetInstance],
    prev: Sequence[DetInstance],
    img_height: int,
    cut_threshold_ratio: float,
) -> bool:
    if not current or not prev:
        return True

    from scipy.optimize import linear_sum_assignment

    threshold = float(img_height) * float(cut_threshold_ratio)
    cost = build_cost_matrix(current, prev)
    if cost.size == 0:
        return True

    row_ind, col_ind = linear_sum_assignment(cost)
    if len(row_ind) == 0:
        return True

    matched = cost[row_ind, col_ind]
    median_dist = float(np.median(matched))
    p90_dist = float(np.percentile(matched, 90))
    unmatched_count = abs(len(current) - len(prev))

    if median_dist > threshold:
        return True
    if p90_dist > threshold * 1.4:
        return True
    if unmatched_count >= 2 and median_dist > threshold * 0.6:
        return True
    return False


def match_ids_hungarian(
    current: Sequence[DetInstance],
    prev: Sequence[DetInstance],
    img_height: int,
    max_match_distance_ratio: float,
) -> List[DetInstance]:
    if not current:
        return []
    if not prev:
        return assign_ids_by_y_position(current)

    from scipy.optimize import linear_sum_assignment

    cost = build_cost_matrix(current, prev)
    row_ind, col_ind = linear_sum_assignment(cost)

    max_match_dist = float(img_height) * float(max_match_distance_ratio)
    prev_ids = {i: int(prev[i].track_id if prev[i].track_id is not None else i) for i in range(len(prev))}

    matched_curr = set()
    for curr_idx, prev_idx in zip(row_ind, col_ind):
        if float(cost[curr_idx, prev_idx]) <= max_match_dist:
            current[curr_idx].track_id = int(prev_ids[prev_idx])
            matched_curr.add(int(curr_idx))

    next_id = max((int(d.track_id) for d in prev if d.track_id is not None), default=-1) + 1
    for i, det in enumerate(current):
        if i not in matched_curr:
            det.track_id = int(next_id)
            next_id += 1

    return list(current)


def assign_track_ids_clean_detection(
    current_raw: Sequence[DetInstance],
    prev_tracked: Sequence[DetInstance],
    img_height: int,
    img_width: int,
    is_first_frame: bool,
    min_conf: float,
    min_area_ratio: float,
    max_persons: int,
    select_mode: str,
    cut_threshold_ratio: float,
    max_match_distance_ratio: float,
) -> List[DetInstance]:
    filtered = filter_person_dets(
        current_raw,
        img_height=img_height,
        img_width=img_width,
        min_conf=min_conf,
        min_area_ratio=min_area_ratio,
        max_persons=max_persons,
        select_mode=select_mode,
    )

    if is_first_frame:
        return assign_ids_by_y_position(filtered)

    is_cut = detect_shot_cut(
        filtered,
        prev_tracked,
        img_height=img_height,
        cut_threshold_ratio=cut_threshold_ratio,
    )
    if is_cut:
        return assign_ids_by_y_position(filtered)

    return match_ids_hungarian(
        filtered,
        prev_tracked,
        img_height=img_height,
        max_match_distance_ratio=max_match_distance_ratio,
    )


def parse_pose_result(data_sample) -> Tuple[np.ndarray, np.ndarray]:
    pred_instances = getattr(data_sample, "pred_instances", None)
    if pred_instances is None:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    keypoints = getattr(pred_instances, "keypoints", None)
    if keypoints is None:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    kp = np.asarray(keypoints)
    if kp.ndim == 3:
        kp = kp[0]
    if kp.ndim != 2 or kp.shape[1] < 2:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    scores = getattr(pred_instances, "keypoint_scores", None)
    if scores is None:
        sc = np.ones((kp.shape[0],), dtype=np.float32)
    else:
        sc = np.asarray(scores)
        if sc.ndim == 2:
            sc = sc[0]
        if sc.ndim == 1:
            sc = sc.astype(np.float32)
        else:
            sc = np.ones((kp.shape[0],), dtype=np.float32)

    if sc.shape[0] != kp.shape[0]:
        sc = np.ones((kp.shape[0],), dtype=np.float32)

    return kp[:, :2].astype(np.float32), sc.astype(np.float32)


def make_footpoint(
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    bbox_xyxy: np.ndarray,
    mode: str,
    left_ankle_idx: int,
    right_ankle_idx: int,
    ankle_thr: float,
    strict_ankle_midpoint: bool,
) -> Optional[Tuple[float, float]]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy.tolist()]

    if mode == "ankle" and keypoints_xy.shape[0] > max(left_ankle_idx, right_ankle_idx):
        lx, ly = keypoints_xy[left_ankle_idx]
        rx, ry = keypoints_xy[right_ankle_idx]
        ls = float(keypoint_scores[left_ankle_idx])
        rs = float(keypoint_scores[right_ankle_idx])

        valid_l = ls >= ankle_thr and np.isfinite(lx) and np.isfinite(ly)
        valid_r = rs >= ankle_thr and np.isfinite(rx) and np.isfinite(ry)

        if valid_l and valid_r:
            return float((lx + rx) * 0.5), float((ly + ry) * 0.5)

        if strict_ankle_midpoint:
            return None

        if valid_l:
            return float(lx), float(ly)
        if valid_r:
            return float(rx), float(ry)

    if mode == "ankle" and strict_ankle_midpoint:
        return None

    # fallback: bbox bottom-center
    return float((x1 + x2) * 0.5), float(y2)


def run_pipeline(args):
    ensure_dependencies(args.id_assign_mode)
    from ultralytics import YOLO
    from mmpose.apis import inference_topdown, init_model as init_pose_model

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.frame_step <= 0:
        raise ValueError("--frame-step must be >= 1")

    H, src_points, dst_points, court_w, court_l = load_homography(args.homography_json)

    print(
        f"[Init] tracking_mode={args.id_assign_mode} "
        f"clean_select_mode={args.clean_select_mode} "
        f"footpoint_mode={args.footpoint_mode}"
    )
    detector = YOLO(args.yolo_weights)
    pose_model = init_pose_model(
        config=args.pose_config,
        checkpoint=args.pose_checkpoint,
        device=args.device,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    print(f"[Video] {video_path.name} fps={fps:.3f} size={width}x{height} frames={frame_count}")

    trajectories: Dict[int, Dict] = {}
    prev_clean_tracked: List[DetInstance] = []
    seen_first_processed = False

    frame_index = -1
    processed = 0
    footpoints_used = 0
    footpoints_skipped_missing_ankles = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1

        if args.max_frames > 0 and frame_index >= args.max_frames:
            break
        if frame_index % int(args.frame_step) != 0:
            continue

        if args.id_assign_mode == "bytetrack":
            det_res = detector.track(
                source=frame,
                persist=True,
                tracker=args.tracker_yaml,
                classes=[0],
                conf=float(args.det_conf),
                iou=float(args.det_iou),
                imgsz=int(args.imgsz),
                device=args.device,
                verbose=False,
            )
            if not det_res:
                continue
            dets = parse_yolo_detections(det_res[0], require_track_id=True)
        else:
            det_res = detector.predict(
                source=frame,
                classes=[0],
                conf=float(args.det_conf),
                iou=float(args.det_iou),
                imgsz=int(args.imgsz),
                device=args.device,
                verbose=False,
            )
            if not det_res:
                dets = []
            else:
                raw_dets = parse_yolo_detections(det_res[0], require_track_id=False)
                dets = assign_track_ids_clean_detection(
                    current_raw=raw_dets,
                    prev_tracked=prev_clean_tracked,
                    img_height=int(height if height > 0 else frame.shape[0]),
                    img_width=int(width if width > 0 else frame.shape[1]),
                    is_first_frame=not seen_first_processed,
                    min_conf=float(args.clean_min_conf),
                    min_area_ratio=float(args.min_area_ratio),
                    max_persons=int(args.max_persons),
                    select_mode=str(args.clean_select_mode),
                    cut_threshold_ratio=float(args.cut_threshold_ratio),
                    max_match_distance_ratio=float(args.max_match_distance_ratio),
                )
                prev_clean_tracked = [
                    DetInstance(
                        bbox_xyxy=np.asarray(d.bbox_xyxy, dtype=np.float32).copy(),
                        score=float(d.score),
                        track_id=int(d.track_id) if d.track_id is not None else None,
                    )
                    for d in dets
                ]
            seen_first_processed = True

        if not dets:
            processed += 1
            if processed % 50 == 0:
                print(f"[Progress] processed={processed} frame_index={frame_index} dets=0")
            continue

        bboxes = np.stack([d.bbox_xyxy for d in dets], axis=0).astype(np.float32)
        try:
            pose_results = inference_topdown(
                pose_model,
                frame,
                bboxes=bboxes,
                bbox_format="xyxy",
            )
        except TypeError:
            pose_results = inference_topdown(
                pose_model,
                frame,
                bboxes,
                bbox_format="xyxy",
            )

        if pose_results is None:
            processed += 1
            continue
        if len(pose_results) != len(dets):
            # Keep strict alignment to detection order
            min_len = min(len(pose_results), len(dets))
            pose_results = pose_results[:min_len]
            dets = dets[:min_len]

        for det, pose_sample in zip(dets, pose_results):
            if det.track_id is None:
                continue

            kp_xy, kp_sc = parse_pose_result(pose_sample)

            footpoint = make_footpoint(
                keypoints_xy=kp_xy,
                keypoint_scores=kp_sc,
                bbox_xyxy=det.bbox_xyxy,
                mode=args.footpoint_mode,
                left_ankle_idx=int(args.left_ankle_index),
                right_ankle_idx=int(args.right_ankle_index),
                ankle_thr=float(args.ankle_score_thr),
                strict_ankle_midpoint=bool(args.strict_ankle_midpoint),
            )
            if footpoint is None:
                footpoints_skipped_missing_ankles += 1
                continue

            foot_x, foot_y = footpoint
            footpoints_used += 1
            world_x, world_y = to_world(H, foot_x, foot_y)

            track = trajectories.setdefault(
                int(det.track_id),
                {
                    "track_id": int(det.track_id),
                    "frames": [],
                },
            )

            if kp_xy.shape[0] > 0:
                kp_pack = [
                    [float(kp_xy[i, 0]), float(kp_xy[i, 1]), float(kp_sc[i])]
                    for i in range(kp_xy.shape[0])
                ]
            else:
                kp_pack = []

            x1, y1, x2, y2 = [float(v) for v in det.bbox_xyxy.tolist()]
            track["frames"].append(
                {
                    "frame_id": f"frame_{frame_index:06d}",
                    "frame_index": int(frame_index),
                    "timestamp": float(frame_index / fps),
                    "bbox": [x1, y1, x2, y2],
                    "det_conf": float(det.score),
                    "pixel_x": float(foot_x),
                    "pixel_y": float(foot_y),
                    "world_x": float(world_x),
                    "world_y": float(world_y),
                    "keypoints_2d": kp_pack,
                }
            )

        processed += 1
        if processed % 50 == 0:
            print(
                f"[Progress] processed={processed} frame_index={frame_index} "
                f"active_dets={len(dets)} tracks={len(trajectories)}"
            )

    cap.release()

    smooth_window = max(1, int(args.smooth_window))
    out_trajectories: List[Dict] = []
    for track_id in sorted(trajectories.keys()):
        traj = trajectories[track_id]
        frames = sorted(traj["frames"], key=lambda x: x["frame_index"])
        if not frames:
            continue

        xs = np.asarray([float(fr["world_x"]) for fr in frames], dtype=np.float32)
        ys = np.asarray([float(fr["world_y"]) for fr in frames], dtype=np.float32)
        sx = moving_average(xs, smooth_window)
        sy = moving_average(ys, smooth_window)

        for i, fr in enumerate(frames):
            fr["smoothed_x"] = float(sx[i])
            fr["smoothed_y"] = float(sy[i])

        out_trajectories.append({"track_id": int(track_id), "frames": frames})

    tracking_tag = "cleanid-hungarian" if args.id_assign_mode == "clean_detection" else "bytetrack"
    payload = {
        "pipeline": f"yolov8n+{tracking_tag}+rtmpose-s",
        "tracking_mode": str(args.id_assign_mode),
        "tracking_params": {
            "det_conf": float(args.det_conf),
            "clean_min_conf": float(args.clean_min_conf),
            "det_iou": float(args.det_iou),
            "min_area_ratio": float(args.min_area_ratio),
            "max_persons": int(args.max_persons),
            "clean_select_mode": str(args.clean_select_mode),
            "cut_threshold_ratio": float(args.cut_threshold_ratio),
            "max_match_distance_ratio": float(args.max_match_distance_ratio),
        },
        "footpoint_definition": (
            "ankle_midpoint_strict"
            if args.footpoint_mode == "ankle" and bool(args.strict_ankle_midpoint)
            else ("ankle_midpoint_with_fallback" if args.footpoint_mode == "ankle" else "bbox_bottom_center")
        ),
        "footpoint_stats": {
            "used_points": int(footpoints_used),
            "skipped_missing_ankles": int(footpoints_skipped_missing_ankles),
        },
        "coordinate_system": "court" if H is not None else "pixel_fallback",
        "video": str(video_path),
        "fps": float(fps),
        "image_width": int(width),
        "image_height": int(height),
        "total_frames": int(frame_count),
        "smooth_window": int(smooth_window),
        "court_width": float(court_w if court_w > 0 else args.court_width),
        "court_length": float(court_l if court_l > 0 else args.court_length),
        "src_points": src_points,
        "dst_points": dst_points,
        "trajectories": out_trajectories,
    }

    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Output] {out_path}")
    print(f"[Tracks] {len(out_trajectories)}")
    print(
        "[Footpoints] "
        f"used={footpoints_used} skipped_missing_ankles={footpoints_skipped_missing_ankles} "
        f"mode={payload['footpoint_definition']}"
    )


if __name__ == "__main__":
    run_pipeline(parse_args())

#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fill template JSON rally hit_timestamps from extracted hit events.\n"
            "For each rally, collect hit times in [start_time, end_time]."
        )
    )
    p.add_argument("--template-dir", default="highlight_dataset3")
    p.add_argument("--hit-events-dir", default="highlight_dataset3/hit_events")
    p.add_argument(
        "--matches",
        nargs="+",
        required=True,
        help="Match ids like: match_13 match_14 ...",
    )
    p.add_argument("--round-decimals", type=int, default=3)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def to_float(raw: Any, default: float = 0.0) -> float:
    try:
        return float(raw)
    except Exception:
        return float(default)


def load_template(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rallies = payload.get("rallies")
    if not isinstance(rallies, list):
        raise ValueError(f"template missing rallies list: {path}")
    return payload, rallies


def load_hit_times(hit_dir: Path, match_id: str) -> List[float]:
    json_path = hit_dir / f"{match_id}.hit_events.json"
    csv_path = hit_dir / f"{match_id}.hit_events.csv"

    times: List[float] = []
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
        events = payload.get("hit_events", [])
        if isinstance(events, list):
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                t = ev.get("time_sec", None)
                if t is None:
                    continue
                times.append(float(t))
    elif csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                t = row.get("time_sec", "")
                if str(t).strip() == "":
                    continue
                times.append(float(t))
    else:
        raise FileNotFoundError(f"missing hit events for {match_id}: {json_path.name} or {csv_path.name}")

    times = sorted(times)
    return times


def fill_rally_hits(rallies: List[Dict[str, Any]], hit_times: List[float], round_decimals: int) -> Tuple[int, int]:
    # O(N_rallies + N_hits) two-pointer scan
    i = 0
    n = len(hit_times)
    used = 0
    for rally in rallies:
        start_t = to_float(rally.get("start_time", rally.get("start_seconds", rally.get("start", 0.0))), 0.0)
        end_t = to_float(rally.get("end_time", rally.get("end_seconds", rally.get("end", start_t))), start_t)
        if end_t < start_t:
            start_t, end_t = end_t, start_t

        while i < n and hit_times[i] < start_t:
            i += 1

        j = i
        cur: List[float] = []
        while j < n and hit_times[j] <= end_t:
            cur.append(round(float(hit_times[j]), int(round_decimals)))
            j += 1

        rally["hit_timestamps"] = cur
        used += len(cur)
        i = j

    return used, len(hit_times)


def main() -> None:
    args = parse_args()
    template_dir = Path(args.template_dir)
    hit_dir = Path(args.hit_events_dir)
    dec = max(0, int(args.round_decimals))

    updated = 0
    for mid_raw in args.matches:
        match_id = str(mid_raw).strip()
        if not match_id.startswith("match_"):
            match_id = f"match_{match_id}"

        tpl_path = template_dir / f"{match_id}_template.json"
        if not tpl_path.exists():
            raise FileNotFoundError(f"template not found: {tpl_path}")

        payload, rallies = load_template(tpl_path)
        hit_times = load_hit_times(hit_dir, match_id)
        used, total = fill_rally_hits(rallies, hit_times, round_decimals=dec)

        if not bool(args.overwrite):
            raise RuntimeError("refuse to overwrite template without --overwrite")

        tpl_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        updated += 1
        print(
            f"[Updated] {tpl_path} rallies={len(rallies)} "
            f"hit_events_total={total} hits_assigned={used}"
        )

    print(f"[Done] updated_templates={updated}")


if __name__ == "__main__":
    main()

"""Build a human-readable validation report from logs/evidence_*.jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evidence_logger import load_evidence_records


def _latest_evidence_file(logs_dir: Path) -> Optional[Path]:
    files = sorted(logs_dir.glob("evidence_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _scenario_checks(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    events = [r.get("event") for r in records]
    mqtt_cmds = [r.get("mqtt_command") for r in records if r.get("event") == "MQTT_PUBLISHED"]
    locked = next((r for r in records if r.get("event") == "SPEAKER_LOCKED"), None)
    other_faces = [r for r in records if r.get("event") == "OTHER_FACE_DETECTED"]
    occlusion_start = [r for r in records if r.get("event") == "OCCLUSION_START"]
    occlusion_end = [r for r in records if r.get("event") == "OCCLUSION_END"]
    reacquired = [r for r in records if r.get("event") == "FACE_REACQUIRED"]
    snapshots = [r for r in records if r.get("event") == "TRACK_SNAPSHOT"]
    error_x_values = [float(r["error_x"]) for r in snapshots if r.get("error_x") is not None]

    speaker_locked = "SPEAKER_LOCKED" in events
    confidence_logged = locked is not None and locked.get("distance") is not None
    timestamps_present = all(r.get("timestamp_iso") for r in records)
    mqtt_logged = len(mqtt_cmds) > 0
    tracking_motion = any(c in mqtt_cmds for c in ("LEFT", "RIGHT", "CENTER", "SEARCH"))

    return {
        "speaker_id_logged": {
            "pass": speaker_locked,
            "detail": locked.get("speaker_id") if locked else "no SPEAKER_LOCKED event",
        },
        "confidence_logged": {
            "pass": confidence_logged,
            "detail": (
                f"dist={locked.get('distance')} sim={locked.get('similarity')}"
                if locked
                else "missing"
            ),
        },
        "timestamps_logged": {
            "pass": timestamps_present,
            "detail": f"{len(records)} records",
        },
        "mqtt_commands_logged": {
            "pass": mqtt_logged,
            "detail": f"{len(mqtt_cmds)} publishes ({', '.join(sorted(set(mqtt_cmds)))})",
        },
        "other_faces_behavior": {
            "pass": len(other_faces) > 0 or any(
                (r.get("other_faces_count") or 0) > 0 for r in snapshots
            ),
            "detail": f"{len(other_faces)} OTHER_FACE_DETECTED events",
        },
        "occlusion_behavior": {
            "pass": len(occlusion_start) > 0 and (len(occlusion_end) > 0 or len(reacquired) > 0),
            "detail": (
                f"start={len(occlusion_start)} end={len(occlusion_end)} "
                f"reacquired={len(reacquired)}"
            ),
        },
        "cross_frame_motion": {
            "pass": tracking_motion and len(error_x_values) >= 3,
            "detail": (
                f"mqtt motion={tracking_motion} "
                f"error_x samples={len(error_x_values)} "
                f"range=[{min(error_x_values) if error_x_values else 0:.1f}, "
                f"{max(error_x_values) if error_x_values else 0:.1f}]"
            ),
        },
    }


def generate_report(records: List[Dict[str, Any]], source: Path) -> str:
    checks = _scenario_checks(records)
    event_counts = Counter(r.get("event", "?") for r in records)
    lines = [
        "# Speaker Lock Evidence Report",
        "",
        f"Source: `{source}`",
        f"Total records: {len(records)}",
        "",
        "## Validation checklist",
        "",
    ]
    for name, result in checks.items():
        status = "PASS" if result["pass"] else "FAIL"
        lines.append(f"- **{name}**: {status} — {result['detail']}")
    lines.extend(["", "## Event summary", ""])
    for event, count in sorted(event_counts.items()):
        lines.append(f"- `{event}`: {count}")
    lines.extend(["", "## Sample timeline (first 20 events)", ""])
    for record in records[:20]:
        event = record.get("event", "?")
        ts = record.get("timestamp_iso", "?")
        extra = {
            k: v
            for k, v in record.items()
            if k not in ("event", "timestamp", "timestamp_iso")
        }
        lines.append(f"- `{ts}` **{event}** {json.dumps(extra, separators=(',', ':'))}")
    all_pass = all(v["pass"] for v in checks.values())
    lines.extend(["", f"## Overall: {'PASS' if all_pass else 'NEEDS REVIEW'}", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate evidence report from JSONL logs.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to evidence JSONL (default: latest in logs/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write markdown report to this file (default: stdout only)",
    )
    args = parser.parse_args()

    logs_dir = REPO_ROOT / "logs"
    source = args.input or _latest_evidence_file(logs_dir)
    if source is None or not source.exists():
        print("No evidence JSONL found. Run tracking with evidence logging first.", file=sys.stderr)
        return 1

    records = load_evidence_records(source)
    report = generate_report(records, source)
    print(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"\nReport saved: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

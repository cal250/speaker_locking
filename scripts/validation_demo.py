"""Print validation protocol and optionally summarize the latest evidence log."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import generate_evidence_report as evidence_report  # noqa: E402
from src.evidence_logger import load_evidence_records

PROTOCOL = """
================================================================================
  SPEAKER LOCK — VALIDATION DEMO PROTOCOL
================================================================================

Prerequisites:
  1. Broker running:     scripts\\start_broker.ps1
  2. Speaker enrolled:   python -m src.enroll
  3. Tracking running:   scripts\\run_validation_demo.ps1  (or run_tracking.ps1)

Evidence is written to: logs\\evidence_YYYYMMDD_HHMMSS.jsonl

--------------------------------------------------------------------------------
SCENARIO A — Lock speaker (baseline)
--------------------------------------------------------------------------------
  1. Sit alone in frame until your name appears (green box).
  2. Press 'l' to lock. Orange LOCKED box should appear.
  3. Stay still ~5 seconds.

  Expected evidence:
    - SPEAKER_LOCKED with speaker_id, distance, similarity, timestamp
    - TRACK_SNAPSHOT rows with locked_face_found=true
    - MQTT_PUBLISHED CENTER (or LEFT/RIGHT fine-tune)

--------------------------------------------------------------------------------
SCENARIO B — Other faces appear (speaker stays locked)
--------------------------------------------------------------------------------
  1. While locked, have a second person enter the frame (or show a photo).
  2. Second person must NOT steal the lock; motor keeps tracking you.

  Expected evidence:
    - OTHER_FACE_DETECTED events (other_faces_count > 0)
    - SPEAKER_LOCKED speaker_id unchanged
    - MQTT still tracks locked speaker (LEFT/RIGHT/CENTER), not SEARCH

--------------------------------------------------------------------------------
SCENARIO C — Temporary occlusion
--------------------------------------------------------------------------------
  1. While locked, cover your face with hand/paper for 2–3 seconds.
  2. Remove cover; system should reacquire and center again.

  Expected evidence:
    - OCCLUSION_START when face disappears
    - MQTT_PUBLISHED SEARCH (optional, if face fully lost)
    - OCCLUSION_END or FACE_REACQUIRED with confidence
    - locked_face_found returns to true in TRACK_SNAPSHOT

--------------------------------------------------------------------------------
SCENARIO D — Speaker moves across frame
--------------------------------------------------------------------------------
  1. While locked, slowly move head left then right across the frame.
  2. Motor should pan to keep you centered.

  Expected evidence:
    - TRACK_SNAPSHOT with changing error_x values
    - MQTT_PUBLISHED LEFT and/or RIGHT commands
    - locked_face_found=true for most snapshots

--------------------------------------------------------------------------------
After all scenarios: press 'q' to quit tracking, then run:
  python scripts\\generate_evidence_report.py --output logs\\validation_report.md
================================================================================
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Speaker lock validation demo helper.")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Also generate a report from the latest evidence JSONL.",
    )
    parser.add_argument(
        "--open-tracking",
        action="store_true",
        help="Launch run_validation_demo.ps1 (Windows only).",
    )
    args = parser.parse_args()

    print(PROTOCOL)

    if args.open_tracking and sys.platform == "win32":
        ps1 = REPO_ROOT / "scripts" / "run_validation_demo.ps1"
        subprocess.Popen(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
            cwd=str(REPO_ROOT),
        )
        print("Started tracking in a new window.")

    if args.report:
        logs_dir = REPO_ROOT / "logs"
        source = evidence_report._latest_evidence_file(logs_dir)
        if source is None:
            print("\nNo evidence file yet.", file=sys.stderr)
            return 1
        records = load_evidence_records(source)
        report = evidence_report.generate_report(records, source)
        out_path = logs_dir / "validation_report.md"
        out_path.write_text(report, encoding="utf-8")
        print(f"\nReport written: {out_path}")
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

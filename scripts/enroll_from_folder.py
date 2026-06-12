"""
Enroll a speaker from existing photos (no live camera).
Usage:
  python scripts/enroll_from_folder.py --name Speaker --images path/to/photos/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.embed import ArcFaceEmbedderONNX
from src.enroll import EnrollConfig, ensure_dirs, load_db, mean_embedding, save_db
from src.haar_5pt import Haar5ptDetector, align_face_5pt


def collect_embeddings(det: Haar5ptDetector, emb: ArcFaceEmbedderONNX, image_paths: list[Path]) -> list[np.ndarray]:
    samples: list[np.ndarray] = []
    for path in image_paths:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Skip unreadable image: {path}")
            continue
        faces = det.detect(frame)
        if not faces:
            print(f"No face in: {path}")
            continue
        face = max(faces, key=lambda f: (f.x2 - f.x1) * (f.y2 - f.y1))
        aligned = align_face_5pt(frame, face.kps, out_size=(112, 112))
        result = emb.embed(aligned)
        samples.append(result.embedding)
        print(f"Captured embedding from {path.name}")
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Enroll speaker from image folder.")
    parser.add_argument("--name", required=True, help="Speaker name for face_db.npz")
    parser.add_argument("--images", required=True, help="Folder with .jpg/.png photos")
    parser.add_argument("--min-samples", type=int, default=3, help="Minimum embeddings required")
    args = parser.parse_args()

    image_dir = Path(args.images)
    if not image_dir.is_dir():
        print(f"Image folder not found: {image_dir}")
        return 1

    image_paths = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not image_paths:
        print(f"No images found in {image_dir}")
        return 1

    cfg = EnrollConfig()
    ensure_dirs(cfg)
    det = Haar5ptDetector(min_size=(70, 70), debug=False)
    emb = ArcFaceEmbedderONNX(debug=False)
    try:
        samples = collect_embeddings(det, emb, image_paths)
    finally:
        det.close()

    if len(samples) < args.min_samples:
        print(f"Need at least {args.min_samples} face embeddings, got {len(samples)}.")
        return 1

    template = mean_embedding(samples)
    db = load_db(cfg)
    db[args.name] = template
    meta = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_dim": int(template.size),
        "method": "mean+L2",
        "samples_total_used": len(samples),
        "source": "scripts/enroll_from_folder.py",
    }
    save_db(cfg, db, meta)
    print(f"Saved speaker '{args.name}' with {len(samples)} samples to {cfg.out_db_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

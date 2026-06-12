"""
Create a test speaker entry in face_db.npz for pipeline validation when no camera is available.
For the real assessment, enroll the actual speaker with: python -m src.enroll
"""
from __future__ import annotations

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


def synthetic_aligned_face(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((112, 112, 3), 180, dtype=np.uint8)
    cv2.ellipse(img, (56, 58), (34, 44), 0, 0, 360, (210, 180, 160), -1)
    cv2.circle(img, (42, 48), 5, (40, 40, 40), -1)
    cv2.circle(img, (70, 48), 5, (40, 40, 40), -1)
    cv2.ellipse(img, (56, 70), (12, 6), 0, 0, 180, (80, 60, 60), 2)
    noise = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    out = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return out


def main() -> int:
    name = "Speaker"
    cfg = EnrollConfig()
    ensure_dirs(cfg)
    person_dir = cfg.crops_dir / name
    person_dir.mkdir(parents=True, exist_ok=True)

    emb = ArcFaceEmbedderONNX(debug=False)
    samples = []
    for i in range(15):
        aligned = synthetic_aligned_face(seed=i)
        crop_path = person_dir / f"bootstrap_{i:02d}.jpg"
        cv2.imwrite(str(crop_path), aligned)
        samples.append(emb.embed(aligned).embedding)

    template = mean_embedding(samples)
    db = load_db(cfg)
    db[name] = template
    meta = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_dim": int(template.size),
        "method": "mean+L2",
        "samples_total_used": len(samples),
        "note": "bootstrap test speaker; replace with live enrollment before assessment demo",
    }
    save_db(cfg, db, meta)
    print(f"Bootstrap speaker '{name}' saved with {len(samples)} synthetic samples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

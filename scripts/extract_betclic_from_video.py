#!/usr/bin/env python3
"""
Extract Betclic card templates from the buyer's video.
Uses assets/2026-03-04 06-13-56.mkv (or passed path).
Deduplicates candidates, then runs interactive labeling.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

VIDEO_PATH = PROJECT_ROOT / "assets" / "2026-03-04 06-13-56.mkv"
TRAINING_FRAMES = PROJECT_ROOT / "training_frames"
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"
CANDIDATES_DIR = PROJECT_ROOT / "debug" / "card_candidates"

DUPLICATE_THRESHOLD = 0.08  # Mean abs diff below this = duplicate


def images_similar(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    x = a.astype(np.float32) / 255.0
    y = b.astype(np.float32) / 255.0
    return np.mean(np.abs(x - y)) < DUPLICATE_THRESHOLD


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Extract Betclic cards from video")
    parser.add_argument("video", nargs="?", default=str(VIDEO_PATH), help="Video path")
    parser.add_argument("--extract-only", action="store_true", help="Only extract & deduplicate, save to debug/betclic_candidates/")
    parser.add_argument("--from-candidates", action="store_true", help="Label from existing debug/betclic_candidates/ (skip extraction)")
    args = parser.parse_args()
    video = Path(args.video)
    if not video.exists():
        print(f"Video not found: {video}")
        print("Usage: python scripts/extract_betclic_from_video.py [video_path]")
        sys.exit(1)

    # Step 1: Extract frames if needed
    betclic_dir = PROJECT_ROOT / "debug" / "betclic_candidates"
    if args.from_candidates and betclic_dir.exists():
        candidates = sorted(betclic_dir.glob("betclic_*.png"))
        unique = []
        for fp in candidates:
            img = cv2.imread(str(fp))
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
                if gray.shape != (40, 40):
                    gray = cv2.resize(gray, (40, 40), interpolation=cv2.INTER_AREA)
                unique.append(gray)
        print(f"Loaded {len(unique)} from betclic_candidates")
    else:
        frames = sorted(TRAINING_FRAMES.glob("*.png")) + sorted(TRAINING_FRAMES.glob("*.jpg"))
        if len(frames) < 10:
            print("Extracting frames...")
            import subprocess
            subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "extract_frames.py"), str(video), "-i", "0.3"],
                cwd=str(PROJECT_ROOT),
                check=True,
            )
            frames = sorted(TRAINING_FRAMES.glob("*.png")) + sorted(TRAINING_FRAMES.glob("*.jpg"))

        from config.table_layout import COMMUNITY_CARDS_REGION, crop_region
        FRAME_W, FRAME_H = 1920, 1080
        GRID_COLS, GRID_ROWS = 3, 3
        TABLE_W, TABLE_H = 640, 360
        CARD_SLOTS = 5
        SIZE = 40

        def get_tables(frame):
            if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            cw, ch = FRAME_W // GRID_COLS, FRAME_H // GRID_ROWS
            tables = []
            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    x, y = c * cw, r * ch
                    crop = frame[y:y+ch, x:x+cw]
                    if crop.shape[:2] != (TABLE_H, TABLE_W):
                        crop = cv2.resize(crop, (TABLE_W, TABLE_H))
                    tables.append(crop)
            return tables

        def get_slots(region):
            h, w = region.shape[:2]
            sw = w // CARD_SLOTS
            return [region[0:h, i*sw:(i+1)*sw] for i in range(CARD_SLOTS)]

        def extract_corner(slot):
            h, w = slot.shape[:2]
            cw, ch = min(SIZE, int(w*0.45)), min(SIZE, int(h*0.35))
            corner = slot[:ch, :cw]
            if corner.size == 0:
                return None
            gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY) if len(corner.shape) == 3 else corner
            return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

        print(f"Processing {len(frames[:80])} frames...", flush=True)
        all_candidates = []
        for fp in sorted(frames)[:80]:
            img = cv2.imread(str(fp))
            if img is None:
                continue
            for table in get_tables(img):
                region = crop_region(table, COMMUNITY_CARDS_REGION)
                for slot in get_slots(region):
                    if np.var(cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY)) < 50:
                        continue
                    c = extract_corner(slot)
                    if c is not None:
                        all_candidates.append(c)

        print(f"Total candidates: {len(all_candidates)}. Deduplicating...", flush=True)
        unique = []
        for c in all_candidates:
            if not any(images_similar(c, u) for u in unique):
                unique.append(c)
    if len(unique) < 20:
        print("Too few unique cards. Try more frames or different video.")
        sys.exit(1)

    if args.extract_only:
        out_dir = PROJECT_ROOT / "debug" / "betclic_candidates"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(unique, 1):
            cv2.imwrite(str(out_dir / f"betclic_{i:03d}.png"), img)
        print(f"Saved {len(unique)} unique Betclic cards to {out_dir}")
        print("Run without --extract-only to label them (AS, KH, 7D, TC, etc.)")
        return

    # Backup generic templates
    backup = PROJECT_ROOT / "assets" / "cards_backup_generic"
    if CARDS_DIR.exists() and not backup.exists():
        import shutil
        backup.mkdir(parents=True, exist_ok=True)
        for p in CARDS_DIR.glob("*.png"):
            if p.name != "README.md":
                shutil.copy2(p, backup / p.name)
        print(f"Backed up generic templates to {backup}")

    # Interactive labeling
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    VALID = {f"{r}{s}" for r in "AKQJT98765432" for s in "HDCS"}

    print("\nLabel each card. Format: AS, KH, 7D, TC (T=10)")
    print("Type 's' to skip, 'q' to quit\n")

    labeled = 0
    for i, img in enumerate(unique):
        if labeled >= 52:
            break
        disp = cv2.resize(img, (200, 200), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Betclic card - label it", disp)
        cv2.waitKey(1)
        try:
            label = input(f"[{i+1}/{len(unique)}] ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            break
        if label == "Q":
            break
        if label == "S" or not label:
            continue
        if len(label) >= 2:
            r, s = label[0], label[-1]
            if r == "1" and "0" in label:
                r = "T"
            name = f"{r}{s}"
            if name in VALID:
                out = CARDS_DIR / f"{name}.png"
                cv2.imwrite(str(out), img)
                labeled += 1
                print(f"  -> {name}.png")
    cv2.destroyAllWindows()
    print(f"\nDone. Labeled {labeled} cards. Run scripts/sync_card_templates.py to sync.")


if __name__ == "__main__":
    main()

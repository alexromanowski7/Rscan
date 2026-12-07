import os
import argparse
import random
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = str(Path.home() / ".config" / "Ultralytics")

import cv2
import numpy as np
from ultralytics import SAM
from ultralytics.utils import TQDM as tqdm

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "data" / "RDD_SPLIT"
DST = ROOT / "data" / "RDD_SEG"

CLASS_MAP = {4: 0}


def read_bboxes(label_path: Path, w: int, h: int):
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cls = int(p[0])
        if cls not in CLASS_MAP:
            continue
        cx, cy, bw, bh = map(float, p[1:5])
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        out.append((CLASS_MAP[cls], [x1, y1, x2, y2]))
    return out


def mask_to_polygon(mask: np.ndarray, bbox, w: int, h: int, eps_frac: float = 0.003):
    mask_u8 = (mask > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if len(c) >= 3]
    if contours:
        c = max(contours, key=cv2.contourArea)
        eps = eps_frac * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float32)
        if len(c) >= 3:
            c[:, 0] /= w
            c[:, 1] /= h
            return np.clip(c, 0, 1)
    x1, y1, x2, y2 = bbox
    rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    rect[:, 0] /= w
    rect[:, 1] /= h
    return np.clip(rect, 0, 1)


def convert_split(split: str, sam: SAM, device, bg_frac: float, limit: int | None, seed: int):
    src_img_dir = SRC / split / "images"
    src_lbl_dir = SRC / split / "labels"
    dst_img_dir = DST / split / "images"
    dst_lbl_dir = DST / split / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(src_img_dir.glob("*.jpg"))
    positives, backgrounds = [], []
    for img in images:
        txt = (src_lbl_dir / img.name).with_suffix(".txt")
        has_cls = False
        if txt.exists():
            for line in txt.read_text().splitlines():
                p = line.split()
                if p and int(p[0]) in CLASS_MAP:
                    has_cls = True
                    break
        (positives if has_cls else backgrounds).append(img)

    rng = random.Random(seed)
    rng.shuffle(backgrounds)
    n_bg = int(len(positives) * bg_frac)
    selected_bg = backgrounds[:n_bg]
    if limit:
        positives = positives[:limit]
        selected_bg = selected_bg[: max(1, limit // 10)]

    print(f"[{split}] pozytywne: {len(positives)}, tła: {len(selected_bg)} (z {len(backgrounds)} dostępnych)")

    for img in selected_bg:
        link = dst_img_dir / img.name
        if not link.exists():
            link.symlink_to(img.resolve())
        lbl = (dst_lbl_dir / img.name).with_suffix(".txt")
        if not lbl.exists():
            lbl.touch()

    n_fallback = 0
    for img in tqdm(positives, desc=f"SAM {split}"):
        link = dst_img_dir / img.name
        if not link.exists():
            link.symlink_to(img.resolve())
        lbl_out = (dst_lbl_dir / img.name).with_suffix(".txt")
        if lbl_out.exists():
            continue

        im = cv2.imread(str(img))
        if im is None:
            print(f"  ! nie można wczytać {img}")
            continue
        h, w = im.shape[:2]
        boxes = read_bboxes((src_lbl_dir / img.name).with_suffix(".txt"), w, h)
        if not boxes:
            lbl_out.touch()
            continue

        res = sam(im, bboxes=[b for _, b in boxes], device=device, verbose=False, save=False)[0]
        masks = res.masks.data.cpu().numpy() if res.masks is not None else []

        lines = []
        for i, (cls, bbox) in enumerate(boxes):
            if i < len(masks) and masks[i].sum() > 0:
                poly = mask_to_polygon(masks[i], bbox, w, h)
            else:
                n_fallback += 1
                poly = mask_to_polygon(np.zeros((h, w), np.uint8), bbox, w, h)
            coords = " ".join(f"{v:.6f}" for v in poly.reshape(-1))
            lines.append(f"{cls} {coords}")
        lbl_out.write_text("\n".join(lines) + "\n")

    print(f"[{split}] gotowe. Fallback do bboxa: {n_fallback} instancji.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--sam", default="weights/sam_b.pt")
    ap.add_argument("--device", default=1)
    ap.add_argument("--bg-frac", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sam = SAM(str(ROOT / args.sam))
    for split in args.split:
        convert_split(split, sam, args.device, args.bg_frac, args.limit, args.seed)
    print(f"\nDataset segmentacyjny: {DST}")


if __name__ == "__main__":
    main()

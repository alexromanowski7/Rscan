import os
import json
import math
import sys
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = str(Path.home() / ".config" / "Ultralytics")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs/segment/rdd_seg_exp1-5/weights/best.pt"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
CALIB = ROOT / "calib/depth_calib.json"
OUT = ROOT / "runs/pipeline"
DZIURY = ROOT / "dziury"
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif")

# iPhone 12 mini
HFOV = 69.4
CAMERA_HEIGHT = 1.10  
USE_CALIB = False      
DEVICE = 1
CONF = 0.25
IMGSZ = 1280
PLANE_THRESH = 0.03
ROI_TOP = 0.45
MAX_DEPTH = 30.0
DEPTH_PCT = 95.0
LIMIT = None
SAVE_VIS = True


# głębia
class DepthEstimator:
    def __init__(self, device):
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()
        self.scale, self.shift = 1.0, 0.0
        if USE_CALIB and CALIB.exists():
            c = json.loads(CALIB.read_text())
            self.scale, self.shift = float(c["scale"]), float(c["shift"])

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        pred = self.model(**inputs).predicted_depth
        h, w = bgr.shape[:2]
        pred = F.interpolate(pred[None], size=(h, w), mode="bicubic", align_corners=False)[0, 0]
        return np.clip(pred.float().cpu().numpy() * self.scale + self.shift, 1e-3, None)


#  piksel -> 3D
def intrinsics(w: int, h: int, hfov_landscape_deg: float):
    """FOV wzdłuż szerokości kadru; w portrait jest węższe niż landscape HFOV."""
    if h > w:
        hfov = math.degrees(2 * math.atan(math.tan(math.radians(hfov_landscape_deg) / 2) * (w / h)))
    else:
        hfov = hfov_landscape_deg
    fx = (w / 2.0) / math.tan(math.radians(hfov) / 2.0)
    return fx, fx, w / 2.0, h / 2.0


def backproject(depth: np.ndarray, fx, fy, cx, cy) -> np.ndarray:
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return np.dstack([(u - cx) * depth / fx, (v - cy) * depth / fy, depth]).astype(np.float32)


# RANSAC 
def fit_plane_svd(pts: np.ndarray):
    c = pts.mean(axis=0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][-1]
    return n, -float(n @ c)


def ransac_plane(pts: np.ndarray, thresh: float = 0.03, iters: int = 300, seed: int = 0):
    if len(pts) < 50:
        return None
    rng = np.random.default_rng(seed)
    best_inl, best_cnt = None, 0
    for _ in range(iters):
        p0, p1, p2 = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(pts @ n - n @ p0) < thresh
        if inl.sum() > best_cnt:
            best_cnt, best_inl = int(inl.sum()), inl
    if best_inl is None:
        return None
    n, d = fit_plane_svd(pts[best_inl])
    inl = np.abs(pts @ n + d) < thresh
    n, d = fit_plane_svd(pts[inl])
    if d < 0:
        n, d = -n, -d
    return n, d, float(inl.mean()), float(np.sqrt(np.mean((pts[inl] @ n + d) ** 2)))


def road_points(points: np.ndarray, masks: np.ndarray, roi_top: float, max_depth: float, max_pts: int = 20000):
    h, w = points.shape[:2]
    roi = np.zeros((h, w), bool)
    roi[int(h * roi_top):] = True
    if len(masks):
        k = max(5, int(0.02 * max(h, w)) | 1)
        roi &= ~(cv2.dilate(masks.any(0).astype(np.uint8), np.ones((k, k), np.uint8)) > 0)
    roi &= points[..., 2] < max_depth
    pts = points[roi]
    if len(pts) > max_pts:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_pts, replace=False)]
    return pts


# wymiary i głębokość
def local_plane(mask: np.ndarray, points: np.ndarray, global_n, global_d):
    m = mask.astype(np.uint8)
    k = max(21, int(0.04 * max(mask.shape)) | 1)
    ring = (cv2.dilate(m, np.ones((k, k), np.uint8)) > 0) & ~mask
    pts = points[ring]
    if len(pts) < 80:
        return global_n, global_d
    fit = ransac_plane(pts, thresh=PLANE_THRESH, iters=200)
    if fit is None:
        return global_n, global_d
    n, d = fit[0], fit[1]
    if abs(n @ global_n) < 0.85:
        return global_n, global_d
    return n, d


def measure(mask: np.ndarray, points: np.ndarray, n: np.ndarray, d: float, depth_pct: float,
            points_relief: np.ndarray | None = None, n_relief=None, d_relief=None):
    pts = points[mask]
    if len(pts) < 10:
        return None
    n_loc, d_loc = local_plane(mask, points, n, d)
    signed = pts @ n_loc + d_loc
    on_plane = pts - np.outer(signed, n_loc)
    a = np.array([1.0, 0, 0]) if abs(n_loc[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n_loc, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_loc, e1)
    uv = np.stack([on_plane @ e1, on_plane @ e2], 1).astype(np.float32)
    (_, (l1, l2), _) = cv2.minAreaRect(uv)
    x, y, bw, bh = cv2.boundingRect(mask.astype(np.uint8))

    if points_relief is not None and n_relief is not None and d_relief is not None:
        below = -(points_relief[mask] @ n_relief + d_relief)
    else:
        below = -signed
    pos = below[below > 0]
    return {
        "length_m": float(max(l1, l2)),
        "width_m": float(min(l1, l2)),
        "area_m2": float(cv2.contourArea(cv2.convexHull(uv))),
        "depth_max_m": float(max(np.percentile(below, depth_pct), 0.0)),
        "depth_mean_m": float(np.mean(pos)) if len(pos) else 0.0,
        "distance_m": float(np.linalg.norm(pts.mean(0))),
        "bbox_px": [int(x), int(y), int(bw), int(bh)],
        "n_pixels": int(mask.sum()),
    }


# wizualizacja
def draw(bgr, masks, infos, depth, plane):
    vis, ov = bgr.copy(), bgr.copy()
    for m in masks:
        ov[m] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
    fs = max(0.5, bgr.shape[1] / 1600); th = max(1, int(2 * fs))
    for m, info in zip(masks, infos):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 255), th)
        if not info:
            continue
        x, y, _, _ = info["bbox_px"]
        txt = (f"{info['length_m']*100:.0f}x{info['width_m']*100:.0f} cm  "
               f"sr {info['depth_mean_m']*100:.1f}  dno {info['depth_max_m']*100:.1f} cm  "
               f"({info['distance_m']:.1f} m)")
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        y0 = max(tht + 4, y - 6)
        cv2.rectangle(vis, (x, y0 - tht - 4), (x + tw + 4, y0 + 4), (0, 0, 0), -1)
        cv2.putText(vis, txt, (x + 2, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    if plane:
        cv2.putText(vis, f"h_kam {plane['camera_height_m']:.2f} m  inliers {plane['inlier_frac']*100:.0f}%  rmse {plane['rmse_m']*100:.1f} cm",
                    (10, int(30 * fs) + 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th, cv2.LINE_AA)
    lo, hi = np.percentile(depth, 2), np.percentile(depth, 98)
    dn = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.hstack([vis, cv2.applyColorMap((255 * (1 - dn)).astype(np.uint8), cv2.COLORMAP_INFERNO)])


def collect_images(src: Path) -> list[Path]:
    if src.is_file():
        return [src]
    files = []
    for p in sorted(src.iterdir()):
        if p.is_file() and p.suffix.lower() in EXTS:
            files.append(p)
    return files


def convert_to_jpg(paths: list[Path], dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for p in paths:
        jpg = dest / (p.stem + ".jpg")
        img = cv2.imread(str(p))
        if img is None:
            try:
                from PIL import Image, ImageOps
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                im.save(jpg, quality=95)
                out.append(jpg)
                print(f"  skonwertowano {p.name} -> {jpg.name}")
                continue
            except Exception as e:
                print(f"  pomijam {p.name}: {e}")
                continue
        cv2.imwrite(str(jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        out.append(jpg)
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            print(f"  skonwertowano {p.name} -> {jpg.name}")
    return out


#  main
def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else DZIURY)
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else (OUT / src.name if src.is_dir() else OUT)
    device = torch.device(f"cuda:{DEVICE}" if torch.cuda.is_available() else "cpu")
    (out_dir / "json").mkdir(parents=True, exist_ok=True)
    (out_dir / "vis").mkdir(parents=True, exist_ok=True)

    seg = YOLO(WEIGHTS)
    depth_est = DepthEstimator(device)

    raw = collect_images(src)
    images = convert_to_jpg(raw, src / "processed" if src.is_dir() else src.parent / "processed")
    if LIMIT:
        images = images[:LIMIT]
    print(f"Źródło: {src}  |  Obrazów: {len(images)}")

    rows = []
    for k, img_path in enumerate(images, 1):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]

        # 1. maska
        r = seg.predict(bgr, imgsz=IMGSZ, conf=CONF, device=DEVICE, retina_masks=True, verbose=False)[0]
        if r.masks is not None and len(r.masks):
            masks = r.masks.data.cpu().numpy().astype(bool)
            confs = r.boxes.conf.cpu().numpy().tolist()
            if masks.shape[1:] != (h, w):
                masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
        else:
            masks, confs = np.zeros((0, h, w), bool), []

        # 2. głębia  3. piksel -> 3D
        depth = depth_est(bgr)
        fx, fy, cx, cy = intrinsics(w, h, HFOV)
        points = backproject(depth, fx, fy, cx, cy)
        points_relief = points.copy()
        plane_relief = ransac_plane(road_points(points_relief, masks, ROI_TOP, MAX_DEPTH * 3), PLANE_THRESH)

        # 4. płaszczyzna + skala z wysokości kamery 
        plane = ransac_plane(road_points(points, masks, ROI_TOP, MAX_DEPTH * 3), PLANE_THRESH)
        if plane is not None:
            n0 = plane[0]
            up = abs(n0[0]) if h > w else abs(n0[1])
            if up < 0.85:
                plane = None
        if plane is not None and CAMERA_HEIGHT:
            s = CAMERA_HEIGHT / plane[1]
            depth, points = depth * s, points * s
            plane = ransac_plane(road_points(points, masks, ROI_TOP, MAX_DEPTH), PLANE_THRESH)

        # 5. L×W ze skali h_kam
        plane_info, infos = None, [None] * len(masks)
        if plane is not None:
            n, d, inl, rmse = plane
            plane_info = {"normal": [float(v) for v in n], "camera_height_m": d, "inlier_frac": inl, "rmse_m": rmse}
            n_r = d_r = None
            if plane_relief is not None:
                n_r, d_r = plane_relief[0], plane_relief[1]
            infos = [measure(m, points, n, d, DEPTH_PCT, points_relief, n_r, d_r) for m in masks]

        record = {
            "image": img_path.name, "width": w, "height": h,
            "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "plane": plane_info,
            "potholes": [dict(id=i, conf=float(c), **info) if info else dict(id=i, conf=float(c), error="brak geometrii")
                         for i, (c, info) in enumerate(zip(confs, infos))],
        }
        (out_dir / "json" / f"{img_path.stem}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        rows += [{"image": img_path.name, **p} for p in record["potholes"]]
        if SAVE_VIS:
            cv2.imwrite(str(out_dir / "vis" / f"{img_path.stem}.jpg"), draw(bgr, masks, infos, depth, plane_info))

        msg = f"[{k}/{len(images)}] {img_path.name}: {len(masks)} ubytków"
        if plane_info:
            msg += f", h_kam={plane_info['camera_height_m']:.2f} m"
        msg += "".join(
            f" | {p['length_m']*100:.0f}x{p['width_m']*100:.0f} cm, śr {p['depth_mean_m']*100:.1f} / dno {p['depth_max_m']*100:.1f} cm"
            for p in record["potholes"] if "length_m" in p)
        print(msg)

    if rows:
        keys = list(dict.fromkeys(k_ for r_ in rows for k_ in r_))
        with open(out_dir / "results.csv", "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for r_ in rows:
                f.write(",".join("" if r_.get(k_) is None else f"{r_[k_]:.4f}" if isinstance(r_[k_], float) else str(r_[k_]).replace(",", ";")
                                 for k_ in keys) + "\n")
    print(f"\nGotowe: {out_dir}")


if __name__ == "__main__":
    main()

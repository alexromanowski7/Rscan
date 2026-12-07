from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs/segment/rdd_seg_exp1-5/weights/best.pt"
DATA = ROOT / "rdd2022_seg.yaml"
TEST = ROOT / "data/RDD_SEG/test"
OUT = ROOT / "figures"
IMGSZ, CONF, IOU_TP = 1280, 0.25, 0.5

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def pr_curve(model):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for split, color in (("val", "tab:blue"), ("test", "tab:orange")):
        m = model.val(data=str(DATA), split=split, imgsz=IMGSZ, batch=8, device=0,
                      plots=False, verbose=False, project="/tmp/seg_eval", name=split, exist_ok=True)
        px, prec = m.seg.curves_results[0][0], m.seg.curves_results[0][1][0]
        name = "walidacyjny" if split == "val" else "testowy"
        ax.plot(px, prec, color=color, lw=2, label=f"zbiór {name} (AP@0,5 = {m.seg.map50:.3f})".replace(".", ","))
    ax.set_xlabel("Czułość")
    ax.set_ylabel("Precyzja")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "pr_curve.pdf")
    fig.savefig(OUT / "pr_curve.png", dpi=200)
    plt.close(fig)


def gt_masks(lbl, h, w):
    masks = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) < 7:
                continue
            pts = (np.array(p[1:], np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            masks.append(m.astype(bool))
    return masks


def iou_matrix(a, b):
    if not a or not b:
        return np.zeros((len(a), len(b)))
    return np.array([[(x & y).sum() / max((x | y).sum(), 1) for y in b] for x in a])


def classify(model):
    """Zwraca listę (obraz, pred, gt, ious_tp, n_fp, n_fn) dla zbioru testowego."""
    rows = []
    for img in sorted((TEST / "images").glob("*.jpg")):
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        gt = gt_masks((TEST / "labels" / img.name).with_suffix(".txt"), h, w)
        r = model.predict(im, imgsz=IMGSZ, conf=CONF, retina_masks=True, device=0, verbose=False)[0]
        pred = [m.astype(bool) for m in r.masks.data.cpu().numpy()] if r.masks is not None else []
        conf = r.boxes.conf.cpu().numpy() if r.masks is not None else np.array([])
        iou = iou_matrix(pred, gt)
        matched_p, matched_g, tp_ious = set(), set(), []
        while iou.size and iou.max() >= IOU_TP:
            i, j = np.unravel_index(iou.argmax(), iou.shape)
            matched_p.add(i); matched_g.add(j); tp_ious.append(iou[i, j])
            iou[i, :] = -1; iou[:, j] = -1
        rows.append(dict(img=img, im=im, gt=gt, pred=pred, conf=conf, tp_ious=tp_ious,
                         n_fp=len(pred) - len(matched_p), n_fn=len(gt) - len(matched_g),
                         best_iou=iou_matrix(pred, gt).max() if pred and gt else 0.0))
    return rows


def pick(rows):
    area = lambda r: sum(m.sum() for m in r["gt"]) / r["gt"][0].size
    tp = [r for r in rows if r["tp_ious"] and r["n_fp"] == 0 and r["n_fn"] == 0
          and np.mean(r["tp_ious"]) > 0.7]
    tp.sort(key=lambda r: -area(r))
    fp = [r for r in rows if not r["gt"] and r["pred"]]
    fp.sort(key=lambda r: -r["conf"].max())
    fn = [r for r in rows if r["gt"] and not r["pred"]]
    fn.sort(key=lambda r: -sum(m.sum() for m in r["gt"]))
    loc = [r for r in rows if r["gt"] and r["pred"] and not r["tp_ious"] and 0.1 < r["best_iou"] < IOU_TP]
    loc.sort(key=lambda r: -area(r))
    return [("a) poprawna detekcja (TP)", tp[0]),
            ("b) fałszywy alarm (FP)", fp[0]),
            ("c) pominięty wybój (FN)", fn[0]),
            ("d) niedokładna maska (IoU < 0,5)", loc[0])]


def render(r):
    vis = r["im"].copy()
    over = vis.copy()
    for m in r["pred"]:
        over[m] = (0, 0, 255)
    vis = cv2.addWeighted(over, 0.4, vis, 0.6, 0)
    t = max(2, vis.shape[1] // 300)
    for m in r["gt"]:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (0, 255, 0), t)
    for m, c in zip(r["pred"], r["conf"]):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (0, 0, 255), t)
        x, y, _, _ = cv2.boundingRect(max(cs, key=cv2.contourArea))
        cv2.putText(vis, f"{c:.2f}", (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, t / 3, (0, 0, 255), t)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def examples(model):
    picks = pick(classify(model))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (title, r) in zip(axes.ravel(), picks):
        ax.imshow(render(r))
        ax.set_title(title)
        ax.set_xlabel(r["img"].name, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[plt.Line2D([], [], color="lime", lw=3, label="adnotacja (SAM)"),
                        plt.Line2D([], [], color="red", lw=3, label="predykcja YOLO26m-seg")],
               loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "przyklady.pdf")
    fig.savefig(OUT / "przyklady.png", dpi=200)
    plt.close(fig)
    for title, r in picks:
        print(f"{title}: {r['img'].name}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    model = YOLO(str(WEIGHTS))
    if not (OUT / "pr_curve.pdf").exists():
        pr_curve(model)
    examples(model)

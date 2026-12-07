# Rscan

Segmentacja wybojów (YOLO26m-seg) i pomiar wymiarów na podstawie mapy głębi Depth Anything V2.

```bash
python pipeline.py <zdjecie_lub_katalog>
```

- `bbox2seg.py` — generowanie masek D40 z bboxów RDD2022 przez SAM
- `train.py` / `train_seg.py` — uczenie detektora / segmentacji
- wagi: `runs/segment/rdd_seg_exp1-5/weights/best.pt`

Datasety `RDD_SPLIT` i `RSRD-dense` oraz checkpointy `epoch*.pt` nie są w repozytorium.

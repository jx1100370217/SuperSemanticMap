"""渲染若干时刻的 2D 检测叠加图 → outputs/preview/ (快速人工浏览)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.dataset import Insight9Dataset
from supersemanticmap.perception import OpenVocabPerception
from supersemanticmap.viz_rerun import inst_color

cfg = yaml.safe_load(open("/home/jx/codes/SuperSemanticMap/config/supersemanticmap.yaml"))
ds = Insight9Dataset(cfg["data"]["bag"], cfg["data"]["cache"],
                     img_long_side=cfg["data"]["img_long_side"],
                     stride=cfg["data"]["map_stride"])
ds.calibrate()
per = OpenVocabPerception(cfg)
out = Path("/home/jx/codes/SuperSemanticMap/outputs/preview")
out.mkdir(exist_ok=True)

for i in [40, 240, 520, 800, 1040]:
    fr = ds.frame(i)
    dets = per.detect(fr.rgb)
    img = cv2.cvtColor(fr.rgb, cv2.COLOR_RGB2BGR).copy()
    overlay = img.copy()
    for k, d in enumerate(dets):
        c = tuple(int(x) for x in inst_color(k + 1)[::-1])
        if d.mask is not None:
            overlay[d.mask] = 0.55 * np.array(c) + 0.45 * overlay[d.mask]
        x0, y0, x1, y1 = d.box.astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
        cv2.putText(img, f"{d.label} {d.score:.2f}", (x0, max(14, y0 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    p = out / f"det_t{fr.t_sec:05.1f}s.jpg"
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(p.name, f"{len(dets)} dets")
print("saved to", out)

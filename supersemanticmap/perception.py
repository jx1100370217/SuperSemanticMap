"""2D 开放词汇实例感知: GroundingDINO 检测 + SAM2 分割 (论文 IV-B 首段, [12][21])."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Detection:
    box: np.ndarray          # (4,) xyxy 像素
    score: float
    label: str               # prompt 类别名 (归一化后)
    mask: np.ndarray | None = None   # (H,W) bool
    track_id: int = -1       # 关联后的实例 ID
    centroid3d: np.ndarray | None = None  # world 系质心 (关联/建图时填)
    pts_w: np.ndarray | None = None       # 反投影 world 点 (N,3)
    cols: np.ndarray | None = None        # 点颜色 (N,3) uint8
    extra: dict = field(default_factory=dict)


class OpenVocabPerception:
    def __init__(self, cfg: dict, device: str = "cuda"):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        p = cfg["perception"]
        self.device = device
        self.proc = AutoProcessor.from_pretrained(p["gdino_model"])
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(
            p["gdino_model"]).to(device).eval()
        self.sam = SAM2ImagePredictor.from_pretrained(p["sam2_model"], device=device)
        self.classes = [c.lower() for c in p["prompts"]]
        self.text = ". ".join(self.classes) + "."
        self.box_thr = p["box_threshold"]
        self.text_thr = p["text_threshold"]
        self.low_thr = p["low_score_threshold"]
        self.max_area_ratio = p["max_det_area_ratio"]

    def _canon_label(self, raw: str) -> str | None:
        """GroundingDINO 返回的短语映射回 prompt 类别.
        按类别名长度降序匹配, 让更具体的类优先 (elevator door 先于 door,
        否则 "elevator door" 短语会被子串 door 抢占)."""
        raw = raw.strip().lower()
        if raw in self.classes:
            return raw
        for c in sorted(self.classes, key=len, reverse=True):
            if c in raw:
                return c
        return None

    @torch.no_grad()
    def detect(self, rgb: np.ndarray) -> list[Detection]:
        """返回按分数降序的检测列表 (含低分段, 供 ByteTrack 式两阶段关联)."""
        H, W = rgb.shape[:2]
        inputs = self.proc(images=rgb, text=self.text, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.gd(**inputs)
        res = self.proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.low_thr,
            text_threshold=self.text_thr, target_sizes=[(H, W)])[0]

        dets: list[Detection] = []
        for box, score, label in zip(res["boxes"].cpu().numpy(),
                                     res["scores"].cpu().numpy(),
                                     res["text_labels"]):
            lab = self._canon_label(label)
            if lab is None:
                continue
            x0, y0, x1, y1 = box
            area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            # 电梯近距离占屏大, 放宽面积上限
            cap = (0.72 if lab in ("elevator", "elevator door") else self.max_area_ratio)
            if area < 120 or area > cap * H * W:
                continue
            dets.append(Detection(box=box.astype(np.float64), score=float(score), label=lab))
        dets.sort(key=lambda d: -d.score)
        dets = self._nms_cross_label(dets)
        if dets:
            self.sam.set_image(rgb)
            boxes = np.stack([d.box for d in dets])
            masks, _, _ = self.sam.predict(box=boxes, multimask_output=False)
            if masks.ndim == 4:  # (N,1,H,W)
                masks = masks[:, 0]
            elif masks.ndim == 3 and len(dets) == 1:
                masks = masks[None, 0] if masks.shape[0] != 1 else masks
            for d, m in zip(dets, masks):
                d.mask = m.astype(bool)
        return dets

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    def _nms_cross_label(self, dets: list[Detection], thr: float = 0.6) -> list[Detection]:
        """跨类别去重 (同一物体被多个 prompt 命中时留最高分)."""
        keep: list[Detection] = []
        for d in dets:
            if all(self._iou(d.box, k.box) < thr for k in keep):
                keep.append(d)
        return keep

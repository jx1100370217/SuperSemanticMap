"""在线增量: 建图的同时并行做 区域生长 / OCR文字标牌 / 实例空间描述.
- 区域生长: 主线程同步 (判定链需顺序), judge_thin 抽稀省 VLM 调用.
- OCR + 实例描述: 异步 worker 线程池 (不阻塞建图主线程; VLM 8299 支持并发).
建图完成后 finalize: 聚类 signs + 区域命名/归属 + 返回全部结果.
效果对齐离线 (grow_regions / mine_signs / describe_instances)."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .text_signs import (DOOR_FACILITY_KW, MIN_CHARS, MIN_CONF, SIGN_H_MAX, SIGN_H_MIN,
                         VERT_ASPECT, SignMiner, SignObs, normalize_text)
from .vlm_region import QwenVL, RegionGrowingEngine

DESC_SCHEMA = {"type": "object", "properties": {
    "what": {"type": "string", "maxLength": 40}, "space": {"type": "string", "maxLength": 40},
    "position": {"type": "string", "maxLength": 60}, "surroundings": {"type": "string", "maxLength": 90}},
    "required": ["what", "space", "position", "surroundings"]}
DESC_PROMPT = ("图中黄框标出的是机器人建图时观测到的一个物体(类别:{label})。请用中文简洁描述:\n"
               "- what: 框内物体是什么\n- space: 所处空间环境(如开放办公区/走廊/电梯厅)\n"
               "- position: 它在该空间中的大致位置\n- surroundings: 周边相邻物体或关系\n只输出JSON。")
OCR_EVERY = 2   # OCR 每几建图帧一次 (对齐离线 mine sample_every=2 的密度; 收尾直接用累积结果)


class OnlineWorkers:
    def __init__(self, ds, cfg, live_dir: str, out_navmap: str):
        self.ds = ds
        self.cfg = cfg
        self.live = Path(live_dir)
        self.navmap = Path(out_navmap)
        self.crops = self.navmap / "inst_crops"
        self.crops.mkdir(parents=True, exist_ok=True)
        self.region = RegionGrowingEngine(ds, [], cfg)
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR()
        self.qwen = QwenVL(cfg["vlm"]["base_url"], cfg["vlm"]["model"])
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.lock = threading.Lock()
        self.sign_obs: list[SignObs] = []
        self.inst_desc: dict = {}
        self._desc_pending: set = set()
        self.n_ocr = 0

    # ---------- 每帧 (建图主线程调用) ----------
    def on_frame(self, i: int, stamp: int, fr):
        cam_xy = fr.T_WC[:3, 3][:2].astype(float)
        # 区域生长 (主线程同步, process 内部 judge_thin 抽稀)
        try:
            self.region.process(i, stamp, cam_xy)
        except Exception as e:
            print(f"  [region {e}]", flush=True)
        # OCR (异步, 每 OCR_EVERY 帧 — 对齐离线 mine sample_every=2 密度, 收尾直接用累积)
        if i % OCR_EVERY == 0:
            self.pool.submit(self._ocr_task, stamp, fr.depth.copy(), fr.valid.copy(),
                             fr.T_WC.copy(), fr.K.copy(), fr.t_sec)

    def on_new_inst(self, inst, det, fr):
        with self.lock:
            if inst.id in self.inst_desc or inst.id in self._desc_pending:
                return
            self._desc_pending.add(inst.id)
        self.pool.submit(self._desc_task, inst.id, det.label, fr.rgb.copy(),
                         det.box.copy(), fr.t_sec)

    # ---------- OCR worker ----------
    def _ocr_task(self, stamp, depth, valid, T_WC, K, t_sec):
        try:
            raw = cv2.imread(str(self.ds.bag / f"all_images/front_1/{stamp}.jpg"))
            if raw is None:
                return
            H4, W4 = raw.shape[:2]
            result, _ = self.ocr(raw)
            self.n_ocr += 1
            if not result:
                return
            H1, W1 = depth.shape
            sx, sy = W1 / W4, H1 / H4
            cam = T_WC[:3, 3]
            ground_z = cam[2] - 1.15
            obs = []
            for box, text, conf in result:
                text = normalize_text(text)
                facility = any(k in text for k in DOOR_FACILITY_KW)
                if conf < (0.5 if facility else MIN_CONF) or len(text.replace(" ", "")) < MIN_CHARS:
                    continue
                xs = [p[0] for p in box]; ys = [p[1] for p in box]
                w = max(xs) - min(xs); h = max(ys) - min(ys)
                if h > VERT_ASPECT * max(w, 1):
                    continue
                u = float(np.mean(xs)) * sx; v = float(np.mean(ys)) * sy
                ui, vi = int(round(u)), int(round(v))
                if not (4 <= ui < W1 - 4 and 4 <= vi < H1 - 4):
                    continue
                patch = depth[vi - 4:vi + 5, ui - 4:ui + 5]
                vm = valid[vi - 4:vi + 5, ui - 4:ui + 5] & (patch > 0.25) & (patch < 15)
                if vm.sum() < 3:
                    continue
                d = float(np.median(patch[vm]))
                xc = (u - K[0, 2]) * d / K[0, 0]; yc = (v - K[1, 2]) * d / K[1, 1]
                pw = T_WC[:3, :3] @ np.array([xc, yc, d]) + cam
                if not (SIGN_H_MIN <= pw[2] - ground_z <= SIGN_H_MAX):
                    continue
                obs.append(SignObs(text, float(conf), pw, t_sec, stamp,
                                   box=(min(xs), min(ys), max(xs), max(ys))))
            if obs:
                with self.lock:
                    self.sign_obs.extend(obs)
        except Exception as e:
            print(f"  [ocr {e}]", flush=True)

    # ---------- 描述 worker ----------
    def _desc_task(self, iid, label, rgb, box, t_sec):
        try:
            H, W = rgb.shape[:2]
            x0, y0, x1, y1 = box
            pad = 0.4 * max(x1 - x0, y1 - y0, 60)
            cx0, cy0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
            cx1, cy1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
            crop = cv2.cvtColor(rgb[cy0:cy1, cx0:cx1], cv2.COLOR_RGB2BGR).copy()
            cv2.rectangle(crop, (int(x0 - cx0), int(y0 - cy0)), (int(x1 - cx0), int(y1 - cy0)), (0, 210, 255), 3)
            hc, wc = crop.shape[:2]
            sc = 420 / max(wc, 1)
            crop = cv2.resize(crop, (int(wc * sc), int(hc * sc)))
            cv2.imwrite(str(self.crops / f"{iid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            d = self.qwen.chat([crop_rgb], DESC_PROMPT.format(label=label), DESC_SCHEMA, timeout=60)
            with self.lock:
                self.inst_desc[iid] = {"id": iid, "label": label, "crop": f"inst_crops/{iid}.jpg",
                                       "best_t": round(t_sec, 1), "region": "", "desc": d}
        except Exception as e:
            print(f"  [desc {iid} {e}]", flush=True)
        finally:
            with self.lock:
                self._desc_pending.discard(iid)

    # ---------- 实时快照 (供 dump_live) ----------
    def snapshot(self) -> dict:
        with self.lock:
            regs = []
            for rid, r in self.region.regions.items():
                if len(r["cells"]) < 6:
                    continue
                cells = np.array(list(r["cells"]), dtype=float) * 0.18
                regs.append({"id": rid, "name": r["name"] or r["kind"] or f"区域{rid}",
                             "cells": cells.round(2).tolist()})
            return {"n_region": len(self.region.regions), "n_sign_obs": len(self.sign_obs),
                    "n_desc": len(self.inst_desc), "n_ocr": self.n_ocr, "regions_live": regs}

    def dump_regions_live(self):
        snap = self.snapshot()
        (self.live / "regions_live.json").write_text(json.dumps(snap["regions_live"]))
        (self.live / "extra.json").write_text(json.dumps(
            {k: snap[k] for k in ("n_region", "n_sign_obs", "n_desc", "n_ocr")}))

    # ---------- 建图后收尾 ----------
    def finalize(self, insts, ext_signs=None, fast=False):
        # fast(停止收尾): 取消排队中的描述/OCR 任务, 只等正在跑的, 让停止更快出图
        self.pool.shutdown(wait=True, cancel_futures=fast)
        # 标牌: 优先用外部完整挖掘结果(保证全); 否则用在线累积观测聚类
        if ext_signs is None:
            miner = SignMiner.__new__(SignMiner)
            ext_signs = miner._to_dicts(miner._cluster(list(self.sign_obs)))
        sign_dicts = ext_signs
        # 区域命名 + 实例/标牌归属 (含 signs 参与命名 signage)
        self.region.finalize_regions(insts + sign_dicts)
        # 补实例描述的 region 字段
        regions_export = self.region.export()
        inst_region = regions_export.get("inst_region", {})
        name_by_rid = {r["id"]: r["name"] for r in regions_export["regions"]}
        for iid, dd in self.inst_desc.items():
            rid = inst_region.get(iid, inst_region.get(str(iid), -1))
            dd["region"] = name_by_rid.get(rid, "")
        return sign_dicts, regions_export, self.inst_desc

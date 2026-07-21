"""SuperSemanticMap 主管线 (论文式(2)三分解: 位姿估计 → 时空实例关联 → 在线地图更新).

帧调度 (论文 V-H 运行率的等比适配):
- 建图帧 ~3.2Hz: 深度 + 几何一致性更新(式7-9) + 背景补充
- 检测帧 ~1.6Hz: GroundingDINO+SAM2 → 运动补偿跟踪(式4-6) → 3D 关联/重激活
  → 实例点融合 + 贝叶斯语义(式10)
- 场景图: 每建图帧后重建空间边 (论文 4D graph 5Hz)
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .dataset import Frame, Insight9Dataset, backproject
from .instance_map import InstanceMap
from .perception import Detection, OpenVocabPerception
from .scene_graph import SceneGraph
from .tracker import MotionCompensatedTracker


class SuperSemanticMapPipeline:
    def __init__(self, cfg: dict, dataset: Insight9Dataset, viz=None):
        self.cfg = cfg
        self.ds = dataset
        self.per = OpenVocabPerception(cfg)
        self.tracker = MotionCompensatedTracker(cfg)
        self.imap = InstanceMap(cfg, self.per.classes)
        self.graph = SceneGraph(cfg, self.imap)
        self.viz = viz
        self.online = None          # OnlineWorkers: 同步区域生长/OCR/实例描述
        self.request_stop = False   # 优雅停止标志: 置 True 后 run 在下一帧 break, 保留已建状态
        self.last_i = -1            # 实际处理到的最后一帧 (停止时收尾用)
        self.track2inst: dict[int, int] = {}
        self._next_inst = 1
        self.timing: dict[str, list] = {k: [] for k in
                                        ["depth", "consist", "detect", "assoc", "graph", "region", "viz"]}

    # ---------- 检测点云提取 ----------
    def _det_points(self, det: Detection, fr: Frame):
        """mask ∩ 有效深度 → world 点 (含边缘腐蚀/深度截断/离散度检查)."""
        m = self.cfg["map"]
        mask = cv2.erode(det.mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        mask &= fr.valid & (fr.depth > m["depth_min"]) & (fr.depth < m["depth_max"])
        if mask.sum() < 30:
            return None, None
        vs, us = np.nonzero(mask)
        z = fr.depth[vs, us]
        med = np.median(z)
        # 深度离散度检查: 玻璃/镜面上的检测深度双峰散乱, 不可入图 (单目深度适配)
        if np.median(np.abs(z - med)) / med > m["depth_mad_max"]:
            return None, None
        keep = np.abs(z - med) < np.maximum(0.5, 0.30 * med)  # mask 溢出的远/近背景点
        vs, us, z = vs[keep], us[keep], z[keep]
        if len(z) < 30:
            return None, None
        x = (us + 0.5 - fr.K[0, 2]) * z / fr.K[0, 0]
        y = (vs + 0.5 - fr.K[1, 2]) * z / fr.K[1, 1]
        pc = np.stack([x, y, z], 1)
        pw = pc @ fr.T_WC[:3, :3].T + fr.T_WC[:3, 3]
        return pw, fr.rgb[vs, us]

    # ---------- 3D 关联 / 重激活 (论文核心贡献) ----------
    def _fuse(self, inst, det: Detection, pw, cols, t: float, tr):
        eps = self.cfg["semantic"]["confusion_eps"]
        if inst.mark_reappeared(t):
            self.imap.change_log.append(
                (t, inst.id, self.imap.classes[inst.dominant], "reappeared"))
        inst.add_points(pw, cols)
        inst.update_semantics(self.per.classes.index(det.label), self.imap.n_classes, eps)
        self.imap.suppress_check(inst, t)
        self.track2inst[tr.id] = inst.id
        tr.centroid3d = inst.centroid
        det.track_id = inst.id
        return inst

    def _associate_3d(self, tr, det: Detection, pw: np.ndarray, cols: np.ndarray, t: float):
        """层级 3D 关联: 绑定校验 → 近距跨类合并 → 同类合并 → 重激活 → 新建.

        跨类近距合并让 monitor/tv screen 这类标签波动进入同一实例,
        由贝叶斯融合(式10)收敛主导类; 动态类(person)用放大的关联半径.
        """
        m = self.cfg["map"]
        cen = np.median(pw, axis=0)
        dyn = det.label in self.imap.dynamic_set
        big = det.label in set(self.cfg["perception"].get("large_classes", []))
        scale = 2.2 if dyn else (1.7 if big else 1.0)  # 动态/大物体质心噪声大

        inst_id = self.track2inst.get(tr.id)
        if inst_id is not None:
            inst = self.imap.instances.get(inst_id)
            if inst is not None and not inst.suppressed:
                if np.linalg.norm(inst.centroid - cen) <= m["center_shift_reinit"] * scale:
                    return self._fuse(inst, det, pw, cols, t, tr)
            # 3D 验证否决 2D 关联 (2D→3D Validation): 解绑走重关联
            self.track2inst.pop(tr.id, None)

        # (a) 近距跨类别合并 (重复检测/标签波动 → 同一 3D 实例)
        inst, d = self.imap.find_nearby(cen, m["merge_dist"] * scale, label=None, active=True)
        # (b) 中距同类合并 (遮挡重现的另一条 track)
        if inst is None:
            inst, d = self.imap.find_nearby(cen, m["center_shift_reinit"] * 0.6 * scale,
                                            label=det.label, active=True)
        # (c) 重激活 inactive 实例 (论文 association/re-activation)
        if inst is None:
            inst, d = self.imap.find_nearby(cen, self.cfg["tracker"]["reactivate_dist"] * scale,
                                            label=det.label, active=False)
        if inst is not None:
            return self._fuse(inst, det, pw, cols, t, tr)

        # (d) 新建 — 仅 confirmed 轨迹 (抑制单帧误检成实例)
        if not tr.confirmed or len(pw) < m["min_pts_new"]:
            tr.centroid3d = cen  # 未建实例也挂 3D 锚, 供投影先验保持关联
            return None
        inst = self.imap.new_instance(det.label, pw, cols, t, self._next_inst)
        self._next_inst += 1
        self.track2inst[tr.id] = inst.id
        tr.centroid3d = inst.centroid
        det.track_id = inst.id
        return inst

    # ---------- 背景 ----------
    def _add_background(self, fr: Frame, dets: list[Detection]):
        m = self.cfg["map"]
        occupied = np.zeros(fr.depth.shape, dtype=bool)
        for d in dets:
            if d.mask is not None:
                occupied |= d.mask
        occupied = cv2.dilate(occupied.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        vmask = fr.valid & ~occupied & (fr.depth > m["depth_min"]) & (fr.depth < m["depth_max"])
        pc, pix = backproject(fr.depth, fr.K, vmask, stride=m["bg_subsample"])
        if len(pc) == 0:
            return
        pw = pc @ fr.T_WC[:3, :3].T + fr.T_WC[:3, 3]
        self.imap.bg.add(pw, fr.rgb[pix[:, 0], pix[:, 1]])

    # ---------- 实时快照 (交互建图页面轮询用) ----------
    def dump_live(self, live_dir, i, end, fps):
        import json
        from pathlib import Path
        d = Path(live_dir); d.mkdir(parents=True, exist_ok=True)
        # 背景点云降采样
        vis = self.imap.bg.visible_mask()
        bp = self.imap.bg.pts.data[vis]; bc = self.imap.bg.cols.data[vis]
        if len(bp) > 60000:
            step = len(bp) // 60000
            bp, bc = bp[::step], bc[::step]
        bp.astype(np.float32).tofile(d / "bg_xyz.bin")
        bc.astype(np.uint8).tofile(d / "bg_rgb.bin")
        # 实例质心/框/类别
        insts = []
        for inst in self.imap.instances.values():
            if inst.suppressed or inst.n_pts < 20:
                continue
            c = inst.centroid
            lo, hi = inst.bbox
            insts.append({"id": inst.id, "label": self.per.classes[inst.dominant],
                          "c": [round(float(v), 2) for v in c],
                          "bbox": [[round(float(v), 2) for v in lo], [round(float(v), 2) for v in hi]],
                          "active": bool(inst.active)})
        prog = {"frame": i + 1, "total": end, "n_inst": len(insts),
                "bg_pts": int(self.imap.bg.pts.n), "fps": round(fps, 2),
                "robot": [round(float(v), 2) for v in self.ds.pose_cam(self.ds.stamps[i])[:3, 3]],
                "edges": len(self.graph.edges), "ver": i + 1}
        (d / "insts.json").write_text(json.dumps(insts))
        (d / "progress.json").write_text(json.dumps(prog))
        if self.online is not None:   # 区域生长实时 + OCR/描述进度
            try:
                self.online.dump_regions_live()
            except Exception:
                pass

    # ---------- 主循环 ----------
    def run(self, start: int = 0, end: int | None = None, log_every: int = 50,
            live_dir=None, snapshot_every: int = 30):
        end = len(self.ds) if end is None else min(end, len(self.ds))
        det_every = self.cfg["data"]["detect_every"]
        t_wall = time.time()
        for i in range(start, end):
            if self.request_stop:   # 优雅停止: 保留已建的实例/背景/区域, 交由收尾导出部分地图
                print(f"[停止] 已建到 {i}/{end} 帧, 中断建图并导出部分地图", flush=True)
                break
            self.last_i = i
            tic = time.time()
            fr = self.ds.frame(i)
            self.timing["depth"].append(time.time() - tic)

            dets: list[Detection] = []
            assoc_ids: set[int] = set()
            if i % det_every == 0:
                # 2) 检测 + 分割
                tic = time.time()
                dets = self.per.detect(fr.rgb)
                self.timing["detect"].append(time.time() - tic)
                # 3) 运动补偿跟踪 + 时空关联
                tic = time.time()
                matched, _, dropped = self.tracker.step(dets, fr.t_sec, fr.K, fr.T_WC)
                for tr in dropped:  # 轨迹终结 → 释放实例绑定 (重现走 3D 重激活)
                    self.track2inst.pop(tr.id, None)
                for tr, det in matched:
                    pw, cols = self._det_points(det, fr)
                    if pw is None:
                        continue
                    inst = self._associate_3d(tr, det, pw, cols, fr.t_sec)
                    if inst is not None:
                        assoc_ids.add(inst.id)
                        if self.online is not None:   # 异步实例描述 (去重, 只首次)
                            self.online.on_new_inst(inst, det, fr)
                self._add_background(fr, dets)
                self.timing["assoc"].append(time.time() - tic)

            # 1) 几何一致性: M_{t-1} vs Q_t (式7-9); 本帧被检测确认的实例免疫消失判定
            tic = time.time()
            self.imap.consistency_update(fr.T_WC, fr.K, fr.depth, fr.valid, fr.t_sec,
                                         immune=frozenset(assoc_ids))
            if i % 2 == 0:  # 背景变化慢, 隔帧更新控制 O(N_bg) 开销
                self.imap.bg.consistency_update(fr.T_WC, fr.K, fr.depth, fr.valid)
            self.timing["consist"].append(time.time() - tic)

            # 4) 场景图
            tic = time.time()
            self.imap.snapshot_trajectories(fr.t_sec)
            if i % self.cfg["graph"]["update_every"] == 0:
                self.graph.rebuild()
            self.timing["graph"].append(time.time() - tic)

            if self.online is not None:   # 同步区域生长 (主线程, 含 VLM 判定) + OCR (异步 submit)
                tic = time.time()
                self.online.on_frame(i, self.ds.stamps[i], fr)
                self.timing["region"].append(time.time() - tic)

            if self.viz is not None:
                tic = time.time()
                self.viz.log_frame(self, fr, dets, detect_frame=(i % det_every == 0))
                self.timing["viz"].append(time.time() - tic)

            fps = (i + 1 - start) / (time.time() - t_wall)
            if (i + 1) % log_every == 0:
                n_act = sum(1 for x in self.imap.instances.values() if x.active and not x.suppressed)
                print(f"[{i+1}/{end}] t={fr.t_sec:6.1f}s inst={n_act}/{len(self.imap.instances)} "
                      f"bg={self.imap.bg.pts.n/1e6:.2f}M edges={len(self.graph.edges)} "
                      f"fps={fps:.2f}", flush=True)
            if live_dir and (i + 1) % snapshot_every == 0:
                self.dump_live(live_dir, i, end, fps)
        if live_dir and self.last_i >= start:
            self.dump_live(live_dir, self.last_i, end, (self.last_i + 1 - start) / (time.time() - t_wall))
        return self

    def timing_report(self) -> str:
        total = sum(float(np.sum(v)) for v in self.timing.values() if v) or 1.0
        rows = [f"{'阶段':<8s} {'占比':>6s} {'总耗时':>8s} {'mean':>9s} {'p95':>9s}  n"]
        for k, v in sorted(self.timing.items(), key=lambda kv: -float(np.sum(kv[1])) if kv[1] else 0):
            if v:
                s = float(np.sum(v))
                rows.append(f"{k:<8s} {s/total*100:5.1f}% {s:7.1f}s {np.mean(v)*1e3:7.1f}ms "
                            f"{np.percentile(v,95)*1e3:7.1f}ms {len(v)}")
        return "\n".join(rows)

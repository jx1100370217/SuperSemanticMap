"""Rerun 可视化 (论文 Fig.3 同款工具): 稠密图/实例地图/场景图/2D 检测/事件时间轴."""
from __future__ import annotations

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

# 实例调色板 (按 ID 取模)
_PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
    [0, 128, 128], [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0],
    [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128]],
    dtype=np.uint8)


def inst_color(iid: int) -> np.ndarray:
    return _PALETTE[iid % len(_PALETTE)]


class RerunViz:
    def __init__(self, rrd_path: str, app_id: str = "SuperSemanticMap"):
        rr.init(app_id, spawn=False)
        rr.save(rrd_path)
        blueprint = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="/world", name="4D Spatio-Temporal Map"),
                rrb.Vertical(
                    rrb.Spatial2DView(origin="/camera", name="2D Detections"),
                    rrb.TextLogView(origin="/events", name="Change Events"),
                    row_shares=[5, 3],
                ),
                column_shares=[7, 3],
            ),
            collapse_panels=True,
        )
        rr.send_blueprint(blueprint)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        self._robot_traj: list[np.ndarray] = []
        self._inst_state: dict[int, tuple[int, bool]] = {}  # id -> (n_pts, active)
        self._bg_logged = 0
        self._n_events = 0
        self._frame_i = 0

    # ---------- 每帧 ----------
    def log_frame(self, pipe, fr, dets, detect_frame: bool):
        rr.set_time("t", duration=fr.t_sec)
        self._frame_i += 1

        # 机器人位姿 + 相机
        T = fr.T_WC
        rr.log("world/robot/cam", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
        rr.log("world/robot/cam", rr.Pinhole(
            image_from_camera=fr.K, resolution=[fr.rgb.shape[1], fr.rgb.shape[0]],
            camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.4))
        self._robot_traj.append(T[:3, 3].copy())
        if self._frame_i % 5 == 0:
            rr.log("world/robot/trajectory", rr.LineStrips3D(
                [np.stack(self._robot_traj)], colors=[[80, 200, 255]], radii=0.015))

        if detect_frame:
            # 2D: 图像 + 检测框
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(fr.rgb, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                rr.log("camera/image", rr.EncodedImage(contents=jpg.tobytes(), media_type="image/jpeg"))
            if dets:
                boxes = np.stack([d.box for d in dets])
                rr.log("camera/detections", rr.Boxes2D(
                    array=boxes, array_format=rr.Box2DFormat.XYXY,
                    labels=[f"{d.label}_{d.track_id}" if d.track_id > 0 else d.label for d in dets],
                    colors=[inst_color(d.track_id if d.track_id > 0 else 19) for d in dets]))
            else:
                rr.log("camera/detections", rr.Clear(recursive=False))
            self._log_instances(pipe, fr.t_sec)
            self._log_graph(pipe)

        # 背景稠密图: 每 120 建图帧全量刷新一次 (latest-at 语义覆盖)
        if self._frame_i % 120 == 0:
            self.log_background(pipe)
        # 变化事件流
        log = pipe.imap.change_log
        while self._n_events < len(log):
            t, iid, lab, ev = log[self._n_events]
            self._n_events += 1
            if ev in ("appeared", "disappeared", "reappeared"):
                lvl = {"appeared": "INFO", "reappeared": "WARN", "disappeared": "ERROR"}[ev]
                rr.log("events", rr.TextLog(f"{lab}_{iid} {ev} @t={t:.1f}s", level=lvl))

    # ---------- 实例 ----------
    def _log_instances(self, pipe, t_now: float):
        for iid, inst in pipe.imap.instances.items():
            key = (inst.n_pts, inst.active and not inst.suppressed)
            if self._inst_state.get(iid) == key:
                continue
            self._inst_state[iid] = key
            lab = pipe.imap.classes[inst.dominant].replace(" ", "_")
            path = f"world/instances/{lab}_{iid}"
            if inst.suppressed or inst.n_pts < 25:
                rr.log(path, rr.Clear(recursive=True))
                continue
            col = inst_color(iid)
            pts = inst.pts.data
            if inst.active:
                n = len(pts)
                step = max(1, n // 20000)
                rr.log(f"{path}/pts", rr.Points3D(pts[::step], colors=np.tile(col, (len(pts[::step]), 1)),
                                                  radii=0.011))
                lo, hi = inst.bbox
                c, hs = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.03)
                rr.log(f"{path}/box", rr.Boxes3D(centers=[c], half_sizes=[hs],
                                                 labels=[f"{lab}_{iid}"], colors=[col],
                                                 show_labels=True))
                if len(inst.traj) >= 2:  # 时间边: 质心轨迹
                    rr.log(f"{path}/traj", rr.LineStrips3D(
                        [np.stack([p for _, p in inst.traj])], colors=[col], radii=0.008))
            else:
                # 消失实例: 灰色幽灵点云保留 (时空记忆, 论文 Fig.3); 优先用消失时刻快照
                src = inst.ghost_pts if inst.ghost_pts is not None else pts
                step = max(1, len(src) // 6000)
                gp = src[::step]
                if len(gp):
                    ghost = np.tile(np.array([150, 150, 150], np.uint8), (len(gp), 1))
                    rr.log(f"{path}/pts", rr.Points3D(gp, colors=ghost, radii=0.006))
                rr.log(f"{path}/box", rr.Clear(recursive=False))
                rr.log(f"{path}/traj", rr.Clear(recursive=False))

    # ---------- 场景图 ----------
    def _log_graph(self, pipe):
        strips_on, strips_beside = [], []
        for a, p, b in pipe.graph.edges:
            ia, ib = pipe.imap.instances.get(a), pipe.imap.instances.get(b)
            if ia is None or ib is None:
                continue
            seg = np.stack([ia.centroid, ib.centroid])
            (strips_on if p == "on" else strips_beside).append(seg)
        rr.log("world/graph/on", rr.LineStrips3D(strips_on, colors=[[255, 140, 0]], radii=0.012)
               if strips_on else rr.Clear(recursive=False))
        rr.log("world/graph/beside", rr.LineStrips3D(strips_beside, colors=[[0, 200, 120]], radii=0.006)
               if strips_beside else rr.Clear(recursive=False))

    # ---------- 背景 ----------
    def log_background(self, pipe, max_pts: int = 900_000):
        bg = pipe.imap.bg
        if bg.pts.n == 0:
            return
        vis = bg.visible_mask()
        pts, cols = bg.pts.data[vis], bg.cols.data[vis]
        step = max(1, len(pts) // max_pts)
        rr.log("world/background", rr.Points3D(pts[::step], colors=cols[::step], radii=0.014))

    def finalize(self, pipe, t_end: float):
        rr.set_time("t", duration=t_end)
        self.log_background(pipe)
        self._log_instances(pipe, t_end)
        self._log_graph(pipe)

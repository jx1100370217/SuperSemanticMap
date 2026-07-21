"""论文 IV-B-1/2: 混合跟踪状态 + 3D→2D 运动补偿 Kalman 跟踪.

状态 S_i = [c_x, c_y, w, h, ċ_x, ċ_y]^T ∈ R^6 (式4).
预测: Ŝ_i(t) = F S_i(t-1) + w_t (式6, 常速度模型);
若实例已有 3D 质心 X_i, 用投影 ĉ_i(t) = π(K·P_t^{-1}·X_i) (式5)
替换预测质心作为先验 —— 补偿相机自运动, 遮挡/激进机动下保持身份.
关联: ByteTrack[33] 式两阶段 (高分先配, 低分兜底) + 类别门控.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .perception import Detection


def project(K: np.ndarray, T_WC: np.ndarray, Xw: np.ndarray) -> tuple[np.ndarray, float]:
    """world 点 → 像素 (u,v) 与相机系深度 z (式5 的 π(K·P_t^{-1}·X))."""
    T_CW = np.linalg.inv(T_WC)
    Xc = T_CW[:3, :3] @ Xw + T_CW[:3, 3]
    z = float(Xc[2])
    if z <= 1e-6:
        return np.array([-1e6, -1e6]), z
    u = Xc[0] / z * K[0, 0] + K[0, 2]
    v = Xc[1] / z * K[1, 1] + K[1, 2]
    return np.array([u, v]), z


class Track:
    """一个实例的 2D tracklet (与 3D 实例通过 instance_id 绑定)."""

    def __init__(self, det: Detection, t: float, track_id: int, cfg: dict):
        x0, y0, x1, y1 = det.box
        self.S = np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.0, 0.0])
        self.P = np.diag([50.0, 50.0, 100.0, 100.0, 400.0, 400.0])
        self.label = det.label
        self.id = track_id
        self.hits = 1
        self.age_t = t          # 最近命中时刻
        self.birth_t = t
        self.confirmed = cfg["tracker"]["n_init"] <= 1
        self.centroid3d: np.ndarray | None = None  # 由 InstanceMap 回填
        self.last_predict_t = t
        self.cfg = cfg["tracker"]

    # ---------- KF ----------
    def predict(self, t: float, K: np.ndarray, T_WC: np.ndarray):
        dt = max(1e-3, t - self.last_predict_t)
        self.last_predict_t = t
        F = np.eye(6)
        F[0, 4] = F[1, 5] = dt
        q = self.cfg
        Q = np.diag([q["q_pos"] * dt, q["q_pos"] * dt, q["q_pos"] * dt, q["q_pos"] * dt,
                     q["q_vel"] * dt, q["q_vel"] * dt]) ** 2
        self.S = F @ self.S
        self.P = F @ self.P @ F.T + Q
        # 3D→2D 运动补偿: 投影先验替换质心 (式5→式6 的 prior)
        if self.centroid3d is not None:
            c_hat, z = project(K, T_WC, self.centroid3d)
            if z > 0.05:
                self.S[0], self.S[1] = c_hat
                # 投影先验可信 → 收紧质心协方差
                self.P[0, 0] = min(self.P[0, 0], 60.0 ** 2)
                self.P[1, 1] = min(self.P[1, 1], 60.0 ** 2)

    def update(self, det: Detection, t: float):
        x0, y0, x1, y1 = det.box
        z = np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
        Hm = np.zeros((4, 6))
        Hm[:4, :4] = np.eye(4)
        R = np.eye(4) * self.cfg["r_meas"] ** 2
        y = z - Hm @ self.S
        S_cov = Hm @ self.P @ Hm.T + R
        Kk = self.P @ Hm.T @ np.linalg.inv(S_cov)
        self.S = self.S + Kk @ y
        self.P = (np.eye(6) - Kk @ Hm) @ self.P
        self.hits += 1
        self.age_t = t
        if self.hits >= max(1, int(self.cfg["n_init"])):
            self.confirmed = True

    @property
    def box(self) -> np.ndarray:
        c_x, c_y, w, h = self.S[:4]
        w, h = max(4.0, w), max(4.0, h)
        return np.array([c_x - w / 2, c_y - h / 2, c_x + w / 2, c_y + h / 2])


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    x0 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y0 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x1 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y1 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    ab = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    return inter / np.clip(aa[:, None] + ab[None] - inter, 1e-9, None)


class MotionCompensatedTracker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tracks: list[Track] = []
        self._next_id = 1

    def _match(self, tracks: list[Track], dets: list[Detection], gate: float):
        """匈牙利匹配 (代价 = -IoU, 类别门控)."""
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        tb = np.stack([t.box for t in tracks])
        db = np.stack([d.box for d in dets])
        iou = iou_matrix(tb, db)
        for i, tr in enumerate(tracks):     # 类别门控: 不同类不许配
            for j, d in enumerate(dets):
                if d.label != tr.label:
                    iou[i, j] = 0.0
        cost = 1.0 - iou
        ri, ci = linear_sum_assignment(cost)
        m, ut, ud = [], set(range(len(tracks))), set(range(len(dets)))
        for i, j in zip(ri, ci):
            if iou[i, j] >= gate:
                m.append((i, j))
                ut.discard(i)
                ud.discard(j)
        return m, sorted(ut), sorted(ud)

    def step(self, dets: list[Detection], t: float, K: np.ndarray,
             T_WC: np.ndarray):
        """一帧关联. 返回 (matched 对, 新建轨迹的检测, 本帧删除的轨迹)."""
        c = self.cfg["tracker"]
        for tr in self.tracks:
            tr.predict(t, K, T_WC)

        box_thr = self.cfg["perception"]["box_threshold"]
        elev = set(self.cfg["perception"].get("elevator_classes", []))
        elev_thr = self.cfg["perception"].get("elevator_high_thr", box_thr)
        def is_hi(d):  # 电梯门 GDINO 置信低, 单独降建实例阈值
            return d.score >= (elev_thr if d.label in elev else box_thr)
        hi = [d for d in dets if is_hi(d)]
        lo = [d for d in dets if not is_hi(d)]

        # 阶段一: 高分检测 vs 全部轨迹
        m1, ut, uh = self._match(self.tracks, hi, c["iou_gate_high"])
        matched: list[tuple[Track, Detection]] = []
        for i, j in m1:
            self.tracks[i].update(hi[j], t)
            hi[j].track_id = self.tracks[i].id
            matched.append((self.tracks[i], hi[j]))
        # 阶段二: 低分检测兜底剩余轨迹 (ByteTrack)
        rest = [self.tracks[i] for i in ut]
        m2, _, _ = self._match(rest, lo, c["iou_gate_low"])
        for i, j in m2:
            rest[i].update(lo[j], t)
            lo[j].track_id = rest[i].id
            matched.append((rest[i], lo[j]))

        # 未匹配高分检测 → 新轨迹
        new_dets = []
        for j in uh:
            d = hi[j]
            tr = Track(d, t, self._next_id, self.cfg)
            self._next_id += 1
            d.track_id = tr.id
            self.tracks.append(tr)
            new_dets.append(d)
            matched.append((tr, d))

        # 清理: 无 3D 锚的轨迹 max_age_s 后删; 有 3D 锚的放宽到 max_age_3d_s
        # (遮挡容忍, 论文投影先验的用途) — 超时后重现走地图层 3D 重激活
        keep, dropped = [], []
        for tr in self.tracks:
            lost = t - tr.age_t
            limit = c.get("max_age_3d_s", 8.0) if tr.centroid3d is not None else c["max_age_s"]
            (keep if lost <= limit else dropped).append(tr)
        self.tracks = keep
        return matched, new_dets, dropped

    def get(self, track_id: int) -> Track | None:
        for tr in self.tracks:
            if tr.id == track_id:
                return tr
        return None

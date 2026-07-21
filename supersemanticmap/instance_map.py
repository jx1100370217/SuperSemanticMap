"""论文 IV-B-3/4: 实例级 3D 地图 + 概率几何一致性更新 + 贝叶斯语义融合.

- 每实例: world 点云(逐点 log-odds) + 类别后验分布 + 出现区间/事件.
- 几何一致性 (式7-9): Δd = d_proj − D(u) 三态分类, log-odds 递归更新(式8),
  Disappeared 点惩罚剪除 → 移走/瞬态物体从地图上消失, 并产生变化事件.
- 语义融合 (式10): P(L=c|z_{1:t}) ∝ P(z_t|c)·P(L=c|z_{1:t-1}), 混淆矩阵观测模型,
  低后验实例被抑制 (transient misclassification).
"""
from __future__ import annotations

import numpy as np

VOXEL_OFF = 1 << 20  # 体素键偏移 (支持 ±~52km 场景)


def voxel_keys(pts: np.ndarray, voxel: float) -> np.ndarray:
    g = np.floor(pts / voxel).astype(np.int64) + VOXEL_OFF
    return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]


class GrowArray:
    """倍增扩容数组 (均摊 O(1) 追加)."""

    def __init__(self, dim: int, dtype):
        self.buf = np.empty((1024, dim) if dim > 1 else (1024,), dtype=dtype)
        self.n = 0

    def append(self, arr: np.ndarray):
        m = len(arr)
        while self.n + m > len(self.buf):
            self.buf = np.concatenate([self.buf, np.empty_like(self.buf)])
        self.buf[self.n:self.n + m] = arr
        self.n += m

    @property
    def data(self) -> np.ndarray:
        return self.buf[:self.n]

    def compact(self, keep: np.ndarray):
        d = self.buf[:self.n][keep]
        self.n = len(d)
        self.buf[:self.n] = d


def geometric_consistency(pts_w: np.ndarray, T_WC: np.ndarray, K: np.ndarray,
                          depth: np.ndarray, valid: np.ndarray,
                          tau_abs: float, tau_rel: float,
                          z_min: float = 0.25, z_max: float = 12.0):
    """式(7)(9): 返回 (state, in_view). state: 0=不可评估 1=Observable 2=Unobservable(遮挡) 3=Disappeared."""
    H, W = depth.shape
    T_CW = np.linalg.inv(T_WC)
    Xc = pts_w @ T_CW[:3, :3].T + T_CW[:3, 3]
    z = Xc[:, 2]
    state = np.zeros(len(pts_w), dtype=np.uint8)
    m = (z > z_min) & (z < z_max)
    if not m.any():
        return state, m
    u = np.full(len(z), -1, dtype=np.int64)
    v = np.full(len(z), -1, dtype=np.int64)
    u[m] = (Xc[m, 0] / z[m] * K[0, 0] + K[0, 2]).astype(np.int64)
    v[m] = (Xc[m, 1] / z[m] * K[1, 1] + K[1, 2]).astype(np.int64)
    inb = m & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not inb.any():
        return state, inb
    ui, vi = u[inb], v[inb]
    ok = valid[vi, ui]
    d_obs = depth[vi, ui]
    d_proj = z[inb]
    tau = np.maximum(tau_abs, tau_rel * np.maximum(d_obs, d_proj))
    dd = d_proj - d_obs
    s = np.zeros(inb.sum(), dtype=np.uint8)
    s[ok & (np.abs(dd) <= tau)] = 1
    s[ok & (dd > tau)] = 2
    s[ok & (dd < -tau)] = 3
    state[inb] = s
    return state, inb


class Instance:
    def __init__(self, iid: int, label_idx: int, n_classes: int, t: float, cfg: dict):
        self.id = iid
        self.cfg = cfg
        m = cfg["map"]
        self.pts = GrowArray(3, np.float32)
        self.cols = GrowArray(3, np.uint8)
        self.lo = GrowArray(1, np.float32)
        self.vox: set[int] = set()
        # 语义: 类别均匀先验 + 首次观测 (式10)
        self.post = np.full(n_classes, 1.0 / n_classes)
        self.n_obs = 0
        self.first_t = t
        self.last_seen_t = t
        self.active = True
        self.suppressed = False
        self.miss_streak = 0
        self.events: list[tuple[float, str]] = [(t, "appeared")]
        self.traj: list[tuple[float, np.ndarray]] = []  # 时间边: 质心轨迹
        self._centroid: np.ndarray | None = None
        self._last_valid_centroid: np.ndarray | None = None  # 点被剪光后仍可查 (4D 记忆)
        self.ghost_pts: np.ndarray | None = None  # 消失时刻的点云快照 (论文 Fig.3 灰色幽灵)
        self.ghost_cols: np.ndarray | None = None
        self.dominant = label_idx

    # ---------- 几何 ----------
    def add_points(self, pts: np.ndarray, cols: np.ndarray):
        m = self.cfg["map"]
        keys = voxel_keys(pts, m["inst_voxel"])
        _, first = np.unique(keys, return_index=True)
        fresh = np.array([keys[i] not in self.vox for i in first])
        idx = first[fresh] if len(first) else first
        if len(idx) == 0:
            return
        self.vox.update(int(k) for k in keys[idx])
        self.pts.append(pts[idx].astype(np.float32))
        self.cols.append(cols[idx])
        self.lo.append(np.full(len(idx), m["logodds_init"], dtype=np.float32))
        self._centroid = None

    def prune(self):
        m = self.cfg["map"]
        keep = self.lo.data > m["logodds_prune"]
        if keep.all():
            return
        dead_keys = voxel_keys(self.pts.data[~keep].astype(np.float64), m["inst_voxel"])
        self.vox.difference_update(int(k) for k in dead_keys)
        self.pts.compact(keep)
        self.cols.compact(keep)
        self.lo.compact(keep)
        self._centroid = None

    @property
    def n_pts(self) -> int:
        return self.pts.n

    @property
    def centroid(self) -> np.ndarray:
        if self._centroid is None and self.n_pts:
            self._centroid = np.median(self.pts.data, axis=0).astype(np.float64)
        if self._centroid is not None:
            self._last_valid_centroid = self._centroid
            return self._centroid
        if self._last_valid_centroid is not None:  # 点已剪光: 返回最后已知位置
            return self._last_valid_centroid
        return np.zeros(3)

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.pts.data
        lo_, hi_ = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
        return lo_.astype(np.float64), hi_.astype(np.float64)

    # ---------- 语义 (式10) ----------
    def update_semantics(self, z_idx: int, n_classes: int, eps: float):
        lik = np.full(n_classes, eps / (n_classes - 1))
        lik[z_idx] = 1.0 - eps
        self.post = self.post * lik
        self.post /= self.post.sum()
        self.n_obs += 1
        self.dominant = int(np.argmax(self.post))

    def mark_disappeared(self, t: float) -> bool:
        """返回 True 表示状态翻转 (active→gone), 调用方据此写事件日志."""
        if self.active:
            self.active = False
            self.events.append((t, "disappeared"))
            if self.n_pts:  # 快照点云 → 4D 记忆的灰色幽灵 (论文 Fig.3)
                step = max(1, self.n_pts // 3000)
                self.ghost_pts = self.pts.data[::step].copy()
                self.ghost_cols = self.cols.data[::step].copy()
                _ = self.centroid  # 刷新 last_valid_centroid
            return True
        return False

    def mark_reappeared(self, t: float) -> bool:
        self.miss_streak = 0
        self.last_seen_t = t
        if not self.active:
            self.active = True
            self.events.append((t, "reappeared"))
            return True
        return False


class BackgroundMap:
    """稠密背景图 (体素哈希) — 论文 Geometric Layer 的 dense 3D model."""

    def __init__(self, cfg: dict):
        self.cfg = cfg["map"]
        self.pts = GrowArray(3, np.float32)
        self.cols = GrowArray(3, np.uint8)
        self.lo = GrowArray(1, np.float32)
        self.vox: dict[int, int] = {}

    def add(self, pts: np.ndarray, cols: np.ndarray):
        keys = voxel_keys(pts, self.cfg["bg_voxel"])
        _, first = np.unique(keys, return_index=True)
        lo = self.lo.data
        prune = self.cfg["logodds_prune"]
        new_i, rev_row, rev_i = [], [], []
        for i in first:
            row = self.vox.get(int(keys[i]))
            if row is None:
                new_i.append(i)
            elif lo[row] <= prune:      # 软删除体素被新观测占据 → 复活覆盖
                rev_row.append(row)
                rev_i.append(i)
        if rev_row:
            self.pts.data[rev_row] = pts[rev_i].astype(np.float32)
            self.cols.data[rev_row] = cols[rev_i]
            lo[rev_row] = self.cfg["logodds_init"]
        if not new_i:
            return
        base = self.pts.n
        for r, i in enumerate(new_i):
            self.vox[int(keys[i])] = base + r
        idx = np.asarray(new_i)
        self.pts.append(pts[idx].astype(np.float32))
        self.cols.append(cols[idx])
        self.lo.append(np.full(len(idx), self.cfg["logodds_init"], dtype=np.float32))

    def consistency_update(self, T_WC, K, depth, valid):
        """对相机附近背景点做式(8)(9) 更新; 软删除 + 批量 compact."""
        n = self.pts.n
        if n == 0:
            return
        cam = T_WC[:3, 3].astype(np.float32)
        d2 = ((self.pts.data - cam) ** 2).sum(1)
        cand = np.nonzero(d2 < (self.cfg["depth_max"] * 1.15) ** 2)[0]
        if len(cand) == 0:
            return
        state, _ = geometric_consistency(
            self.pts.data[cand].astype(np.float64), T_WC, K, depth, valid,
            self.cfg["tau_abs"], self.cfg["tau_rel"],
            self.cfg["depth_min"], self.cfg["depth_max"])
        lo = self.lo.data
        hit_i = cand[state == 1]
        dis_i = cand[state == 3]
        lo[hit_i] = np.minimum(lo[hit_i] + self.cfg["logodds_hit"], self.cfg["logodds_max"])
        lo[dis_i] = np.maximum(lo[dis_i] + self.cfg["logodds_miss"], self.cfg["logodds_min"])
        # 死点(软删除)超过阈值才物理 compact + 重建索引 (避免频繁 O(N) 重建)
        dead = lo <= self.cfg["logodds_prune"]
        if int(dead.sum()) > max(2000, 0.01 * n):
            keep = ~dead
            self.pts.compact(keep)
            self.cols.compact(keep)
            self.lo.compact(keep)
            keys_all = voxel_keys(self.pts.data.astype(np.float64), self.cfg["bg_voxel"])
            self.vox = {int(k): i for i, k in enumerate(keys_all)}

    def visible_mask(self) -> np.ndarray:
        """显示/导出用: 过滤软删除点."""
        return self.lo.data > self.cfg["logodds_prune"]


class InstanceMap:
    def __init__(self, cfg: dict, classes: list[str]):
        self.cfg = cfg
        self.classes = classes
        self.n_classes = len(classes)
        self.instances: dict[int, Instance] = {}
        self.bg = BackgroundMap(cfg)
        self.dynamic_set = set(cfg["perception"]["dynamic_classes"])
        self.change_log: list[tuple[float, int, str, str]] = []  # (t, id, label, event)

    # ---------- 实例生命周期 ----------
    def new_instance(self, label: str, pts: np.ndarray, cols: np.ndarray, t: float,
                     iid: int) -> Instance:
        inst = Instance(iid, self.classes.index(label), self.n_classes, t, self.cfg)
        inst.add_points(pts, cols)
        inst.update_semantics(self.classes.index(label), self.n_classes,
                              self.cfg["semantic"]["confusion_eps"])
        inst.traj.append((t, inst.centroid.copy()))
        self.instances[iid] = inst
        self.change_log.append((t, iid, label, "appeared"))
        return inst

    def find_nearby(self, centroid: np.ndarray, max_dist: float, label: str | None = None,
                    active: bool | None = None,
                    exclude: set[int] = frozenset()) -> tuple[Instance | None, float]:
        """最近实例查询. label=None 时跨类别 (标签波动交给贝叶斯融合收敛)."""
        best, best_d = None, max_dist
        for inst in self.instances.values():
            if inst.suppressed or inst.id in exclude or inst.n_pts == 0:
                continue
            if active is not None and inst.active != active:
                continue
            if label is not None and self.classes[inst.dominant] != label:
                continue
            d = float(np.linalg.norm(inst.centroid - centroid))
            if d < best_d:
                best, best_d = inst, d
        return best, best_d

    # ---------- 每建图帧: 几何一致性 (式7-9) ----------
    def consistency_update(self, T_WC, K, depth, valid, t: float,
                           immune: frozenset[int] = frozenset()):
        """immune: 近期被 2D 检测关联的实例 — 观测优先, 跳过消失累积
        (单目深度帧间噪声与 τ 同量级, 无此保护会与检测复活形成拉锯)."""
        m = self.cfg["map"]
        for inst in self.instances.values():
            if inst.suppressed or inst.n_pts == 0:
                continue
            state, in_view = geometric_consistency(
                inst.pts.data.astype(np.float64), T_WC, K, depth, valid,
                m["tau_abs"], m["tau_rel"], m["depth_min"], m["depth_max"])
            lo = inst.lo.data
            dyn = self.classes[inst.dominant] in self.dynamic_set
            miss = m["logodds_miss"] * (1.6 if dyn else 1.0)  # 动态类加速剪除
            obs_m = state == 1
            dis_m = state == 3
            lo[obs_m] = np.minimum(lo[obs_m] + m["logodds_hit"], m["logodds_max"])
            lo[dis_m] = np.maximum(lo[dis_m] + miss, m["logodds_min"])
            inst.prune()

            n_eval = int(obs_m.sum() + dis_m.sum())
            if inst.id in immune:
                inst.miss_streak = 0
                continue
            if inst.active and n_eval >= max(25, 0.3 * max(inst.n_pts, 1)):
                if dis_m.sum() > m["disappear_ratio"] * n_eval:
                    inst.miss_streak += 1
                    if inst.miss_streak >= m["disappear_confirm"]:
                        if inst.mark_disappeared(t):
                            self.change_log.append(
                                (t, inst.id, self.classes[inst.dominant], "disappeared"))
                elif obs_m.sum() > 0.3 * n_eval:
                    inst.miss_streak = 0
                    inst.last_seen_t = t
            if inst.active and inst.n_pts < m["min_pts_instance"]:
                if inst.mark_disappeared(t):
                    self.change_log.append((t, inst.id, self.classes[inst.dominant], "disappeared"))

    # ---------- 语义抑制 ----------
    def suppress_check(self, inst: Instance, t: float):
        s = self.cfg["semantic"]
        if (not inst.suppressed and inst.n_obs >= s["min_obs_prune"]
                and inst.post.max() < s["posterior_prune"]):
            inst.suppressed = True
            inst.active = False
            self.change_log.append((t, inst.id, self.classes[inst.dominant], "suppressed"))

    def snapshot_trajectories(self, t: float):
        for inst in self.instances.values():
            if inst.active and not inst.suppressed and inst.n_pts:
                if not inst.traj or np.linalg.norm(inst.traj[-1][1] - inst.centroid) > 0.15:
                    inst.traj.append((t, inst.centroid.copy()))

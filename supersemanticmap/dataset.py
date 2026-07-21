"""数据加载: YR-ROBOT insight9 0709 包 → SuperSemanticMap 输入流.

输入 (论文 III 节): RGB 帧 C_{1:T} + 深度帧 D_{1:T} + 位姿 P_{1:T}.
- RGB: all_images/front_1/<stamp_ns>.jpg (~6.35Hz, 4K)
- 位姿: insight9_vio_odometry.csv (/insight/vio_100hz, world 系米制) SE3 插值到帧时刻
- 深度: 数据包无 LiDAR/深度 → MoGe-2 度量单目深度替代 (论文用 LiDAR 深度, 见 README 差异说明)
- 内参: 无标定 → MoGe-2 多帧联合估计取中值后固定
"""
from __future__ import annotations

import bisect
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class Frame:
    idx: int                 # 处理序号
    stamp_ns: int            # 成像时刻
    t_sec: float             # 相对起始秒
    rgb: np.ndarray          # (H,W,3) uint8, 已缩放
    depth: np.ndarray        # (H,W) float32 米制
    valid: np.ndarray        # (H,W) bool 深度有效掩码
    K: np.ndarray            # (3,3) 缩放后内参
    T_WC: np.ndarray         # (4,4) world<-camera(光学系 x右y下z前)


class VIOInterpolator:
    """VIO 100Hz 位姿 → 任意时刻 SE3 (位置线性 + 姿态 Slerp)."""

    def __init__(self, csv_path: Path):
        ts, pos, quat = [], [], []
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                ts.append(int(row["header_stamp_ns"]))
                pos.append([float(row["pos_x"]), float(row["pos_y"]), float(row["pos_z"])])
                quat.append([float(row["ori_x"]), float(row["ori_y"]),
                             float(row["ori_z"]), float(row["ori_w"])])
        order = np.argsort(ts, kind="stable")
        ts = np.asarray(ts, dtype=np.int64)[order]
        uniq = np.concatenate([[True], np.diff(ts) > 0])  # Slerp 要求严格递增
        self.ts = ts[uniq]
        self.pos = np.asarray(pos)[order][uniq]
        self.rots = Rotation.from_quat(np.asarray(quat)[order][uniq])
        self.slerp = Slerp(self.ts.astype(np.float64), self.rots)

    @property
    def t_range_ns(self) -> tuple[int, int]:
        return int(self.ts[0]), int(self.ts[-1])

    def pose(self, stamp_ns: int) -> np.ndarray:
        """T_WB: world <- VIO body (x左 y上 z前, 已由 IMU 重力与运动方向验证)."""
        s = float(np.clip(stamp_ns, self.ts[0], self.ts[-1]))
        i = np.searchsorted(self.ts, s)
        i = np.clip(i, 1, len(self.ts) - 1)
        t0, t1 = self.ts[i - 1], self.ts[i]
        a = 0.0 if t1 == t0 else (s - t0) / (t1 - t0)
        T = np.eye(4)
        T[:3, 3] = (1 - a) * self.pos[i - 1] + a * self.pos[i]
        T[:3, :3] = self.slerp(s).as_matrix()
        return T


class Insight9Dataset:
    """front_1 帧流 + VIO 位姿 + MoGe-2 深度(带磁盘缓存)."""

    def __init__(self, bag_dir: str, cache_dir: str, img_long_side: int = 1280,
                 stride: int = 2, R_BC: np.ndarray | None = None,
                 t_BC: np.ndarray | None = None, device: str = "cuda"):
        self.bag = Path(bag_dir)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.long_side = img_long_side
        self.device = device

        self.vio = VIOInterpolator(self.bag / "insight9_vio_odometry.csv")
        stamps = sorted(int(p.stem) for p in (self.bag / "all_images/front_1").glob("*.jpg"))
        lo, hi = self.vio.t_range_ns
        stamps = [s for s in stamps if lo <= s <= hi]
        self.stamps = stamps[::stride]
        self.t0_ns = self.stamps[0]

        # T_BC: VIO body(x左y上z前) <- 相机光学系(x右y下z前) = 绕 z 转 180°
        self.T_BC = np.eye(4)
        self.T_BC[:3, :3] = R_BC if R_BC is not None else np.diag([-1.0, -1.0, 1.0])
        if t_BC is not None:
            self.T_BC[:3, 3] = t_BC

        self._model = None
        self._fov_x: float | None = None  # 固定水平 FOV(度), calibrate() 后设置

    def __len__(self):
        return len(self.stamps)

    # ---------- MoGe-2 ----------
    def _lazy_model(self):
        if self._model is None:
            import torch
            from moge.model.v2 import MoGeModel
            self._model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(self.device).eval()
        return self._model

    def _read_rgb(self, stamp_ns: int) -> np.ndarray:
        img = cv2.imread(str(self.bag / f"all_images/front_1/{stamp_ns}.jpg"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        s = self.long_side / max(h, w)
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

    def _infer_moge(self, rgb: np.ndarray, fov_x: float | None):
        import torch
        t = torch.tensor(rgb / 255.0, dtype=torch.float32, device=self.device).permute(2, 0, 1)
        with torch.no_grad():
            out = self._lazy_model().infer(t, fov_x=fov_x)
        return out

    def calibrate(self, n_probe: int = 40) -> float:
        """多帧估计水平 FOV 取中值并固定 (内参是常数)."""
        cal_file = self.cache / "fov_x.txt"
        if cal_file.exists():
            self._fov_x = float(cal_file.read_text())
            return self._fov_x
        idxs = np.linspace(0, len(self.stamps) - 1, n_probe).astype(int)
        fovs = []
        for i in idxs:
            rgb = self._read_rgb(self.stamps[i])
            out = self._infer_moge(rgb, None)
            K = out["intrinsics"].cpu().numpy()
            fovs.append(2 * np.degrees(np.arctan(0.5 / K[0, 0])))
        self._fov_x = float(np.median(fovs))
        cal_file.write_text(f"{self._fov_x:.6f}")
        (self.cache / "fov_x_all.txt").write_text("\n".join(f"{v:.3f}" for v in fovs))
        return self._fov_x

    # ---------- 帧访问 ----------
    def pose_cam(self, stamp_ns: int) -> np.ndarray:
        """T_WC = T_WB · T_BC (论文式(3))."""
        return self.vio.pose(stamp_ns) @ self.T_BC

    def frame(self, i: int) -> Frame:
        stamp = self.stamps[i]
        rgb = self._read_rgb(stamp)
        H, W = rgb.shape[:2]
        npz = self.cache / f"{stamp}.npz"
        if npz.exists():
            z = np.load(npz)
            depth, valid, K = z["depth"].astype(np.float32), z["valid"], z["K"]
        else:
            assert self._fov_x is not None, "先调用 calibrate()"
            out = self._infer_moge(rgb, self._fov_x)
            depth = out["depth"].cpu().numpy().astype(np.float32)
            valid = np.isfinite(depth) & out["mask"].cpu().numpy().astype(bool)
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0)
            Kn = out["intrinsics"].cpu().numpy()
            K = Kn.copy()
            K[0] *= W
            K[1] *= H
            np.savez_compressed(npz, depth=depth.astype(np.float16), valid=valid, K=K)
            depth = depth.astype(np.float32)
        return Frame(idx=i, stamp_ns=stamp, t_sec=(stamp - self.t0_ns) / 1e9,
                     rgb=rgb, depth=depth, valid=valid, K=K.astype(np.float64),
                     T_WC=self.pose_cam(stamp))


def backproject(depth: np.ndarray, K: np.ndarray, valid: np.ndarray,
                stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """深度图 → 相机系点云. 返回 (N,3) 点与对应像素索引 (N,2)[v,u]."""
    H, W = depth.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    vs, us = vs.ravel(), us.ravel()
    m = valid[vs, us]
    vs, us = vs[m], us[m]
    z = depth[vs, us]
    x = (us + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (vs + 0.5 - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], 1), np.stack([vs, us], 1)

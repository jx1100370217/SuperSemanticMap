"""验证 T_BC (VIO body <- front_1 光学系) 的旋转假设.

方法: 取若干对相隔 ~1s 的帧, 帧 A 深度反投影 → world → 投到帧 B,
比较投影深度与帧 B 深度的中位相对残差; 并检查 world 点云的 z 分布
(z-up 世界中地面应为水平薄层). 残差最小的假设胜出.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.dataset import Insight9Dataset, backproject

BAG = "/home/jx/datas/0709/20260709_085938/YR-ROBOT-1421823017780_20260709_085938"
CACHE = "/home/jx/codes/SuperSemanticMap/outputs/depth_cache_verify"

Rz180 = np.diag([-1.0, -1.0, 1.0])
I3 = np.eye(3)
# 其他正交候选: 光学系绕 x/y 翻转组合
Rx180 = np.diag([1.0, -1.0, -1.0])
Ry180 = np.diag([-1.0, 1.0, -1.0])
HYPOTHESES = {"Rz180(x左y上z前)": Rz180, "I(注释所称)": I3, "Rx180": Rx180, "Ry180": Ry180}


def reproj_err(ds, fa, fb):
    pts_c, _ = backproject(fa.depth, fa.K, fa.valid & (fa.depth > 0.3) & (fa.depth < 12), stride=6)
    if len(pts_c) < 500:
        return np.nan, 0
    Pw = (fa.T_WC[:3, :3] @ pts_c.T).T + fa.T_WC[:3, 3]
    T_CW = np.linalg.inv(fb.T_WC)
    Pc = (T_CW[:3, :3] @ Pw.T).T + T_CW[:3, 3]
    z = Pc[:, 2]
    m = z > 0.3
    Pc = Pc[m]; z = z[m]
    u = (Pc[:, 0] / z * fb.K[0, 0] + fb.K[0, 2]).astype(int)
    v = (Pc[:, 1] / z * fb.K[1, 1] + fb.K[1, 2]).astype(int)
    H, W = fb.depth.shape
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if inb.sum() < 200:
        return np.nan, int(inb.sum())
    zb = fb.depth[v[inb], u[inb]]
    ok = fb.valid[v[inb], u[inb]] & (zb > 0.3)
    rel = np.abs(z[inb][ok] - zb[ok]) / zb[ok]
    return float(np.median(rel)), int(ok.sum())


def main():
    ds0 = Insight9Dataset(BAG, CACHE, img_long_side=1280, stride=1)
    fov = ds0.calibrate(n_probe=40)
    fovs = [float(x) for x in (Path(CACHE) / "fov_x_all.txt").read_text().split()]
    print(f"FOV_x 中值={fov:.2f}°  p25={np.percentile(fovs,25):.2f} p75={np.percentile(fovs,75):.2f}")

    # 挑机器人移动中的帧对: 每 60 帧取一对 (间隔 6 帧 ≈ 0.95s)
    pairs = [(i, i + 6) for i in range(100, len(ds0.stamps) - 10, 60)][:12]

    for name, R in HYPOTHESES.items():
        ds = Insight9Dataset(BAG, CACHE, img_long_side=1280, stride=1, R_BC=R)
        ds._fov_x = fov
        errs, zs = [], []
        for ia, ib in pairs:
            fa, fb = ds.frame(ia), ds.frame(ib)
            dist = np.linalg.norm(fa.T_WC[:3, 3] - fb.T_WC[:3, 3])
            if dist < 0.15:
                continue
            e, n = reproj_err(ds, fa, fb)
            if np.isfinite(e):
                errs.append(e)
            pts_c, _ = backproject(fa.depth, fa.K, fa.valid, stride=10)
            Pw = (fa.T_WC[:3, :3] @ pts_c.T).T + fa.T_WC[:3, 3]
            zs.append(Pw[:, 2])
        z_all = np.concatenate(zs)
        lo, hi = np.percentile(z_all, [1, 99])
        print(f"{name:22s} 重投影中位相对残差={np.median(errs):.4f} (n_pair={len(errs)}) "
              f"world-z 1%={lo:+.2f} 99%={hi:+.2f} 跨度={hi-lo:.2f}m")


if __name__ == "__main__":
    main()

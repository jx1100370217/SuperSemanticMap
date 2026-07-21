"""导出导航地图 bundle → outputs/navmap/ (交互式导航页面的数据源).

内容: 背景/实例点云(二进制)、instances.json、graph.json、scene_graph.txt、
BEV 占据栅格(机器人轨迹 z 为地面参考)、robot.json(末位姿+轨迹)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

CAM_HEIGHT = 1.15   # 相机(VIO body)距地面高度, 由外参验证得出
GRID_RES = 0.08     # 占据栅格分辨率 (m)
OBST_LO, OBST_HI = 0.20, 1.70   # 障碍高度带 (相对地面; 下限容忍单目深度地面噪声)
INFLATE_M = 0.22    # 障碍膨胀半径 (机器人半径)
FREE_TRAJ_R = 0.45  # 轨迹周边强制自由半径 (机器人走过的走廊)


def _downsample(pts: np.ndarray, cols: np.ndarray, max_n: int):
    if len(pts) <= max_n:
        return pts, cols
    idx = np.linspace(0, len(pts) - 1, max_n).astype(np.int64)
    return pts[idx], cols[idx]


def _densify(traj: np.ndarray, step: float = 0.1) -> np.ndarray:
    """轨迹线性重采样到 step 间距 (自由走廊连续性)."""
    out = [traj[0]]
    for a, b in zip(traj[:-1], traj[1:]):
        d = np.linalg.norm(b[:2] - a[:2])
        n = max(1, int(np.ceil(d / step)))
        for i in range(1, n + 1):
            out.append(a + (b - a) * i / n)
    return np.stack(out)


def build_occupancy(all_pts: np.ndarray, traj_xyz: np.ndarray, out: Path) -> dict:
    """BEV 占据栅格: 0=free 1=obstacle 2=unknown."""
    traj_xyz = _densify(np.asarray(traj_xyz, dtype=np.float64))
    xy_min = all_pts[:, :2].min(0) - 0.5
    xy_max = all_pts[:, :2].max(0) + 0.5
    W = int(np.ceil((xy_max[0] - xy_min[0]) / GRID_RES))
    H = int(np.ceil((xy_max[1] - xy_min[1]) / GRID_RES))
    grid = np.full((H, W), 2, dtype=np.uint8)

    tree = cKDTree(traj_xyz[:, :2])
    # 每点相对局部地面的高度 (地面 = 最近轨迹点 z - CAM_HEIGHT)
    _, ni = tree.query(all_pts[:, :2], k=1, workers=-1)
    rel_h = all_pts[:, 2] - (traj_xyz[ni, 2] - CAM_HEIGHT)

    gx = ((all_pts[:, 0] - xy_min[0]) / GRID_RES).astype(np.int64).clip(0, W - 1)
    gy = ((all_pts[:, 1] - xy_min[1]) / GRID_RES).astype(np.int64).clip(0, H - 1)
    free_m = rel_h < OBST_LO
    np.minimum.at(grid, (gy[free_m], gx[free_m]), 0)          # 地面点 → free
    obst_m = (rel_h >= OBST_LO) & (rel_h <= OBST_HI)
    grid[gy[obst_m], gx[obst_m]] = 1                          # 障碍带点 → obstacle 覆盖

    # 轨迹走过处强制自由
    r = int(np.ceil(FREE_TRAJ_R / GRID_RES))
    tgx = ((traj_xyz[:, 0] - xy_min[0]) / GRID_RES).astype(np.int64).clip(0, W - 1)
    tgy = ((traj_xyz[:, 1] - xy_min[1]) / GRID_RES).astype(np.int64).clip(0, H - 1)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            yy = (tgy + dy).clip(0, H - 1)
            xx = (tgx + dx).clip(0, W - 1)
            grid[yy, xx] = 0

    # 膨胀障碍 (曼哈顿圆核)
    import cv2
    k = int(np.ceil(INFLATE_M / GRID_RES))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    obst = (grid == 1).astype(np.uint8)
    inflated = cv2.dilate(obst, kernel)
    nav = grid.copy()
    nav[(inflated == 1)] = 1  # 膨胀后的不可走区
    (out / "grid_raw.bin").write_bytes(grid.tobytes())
    (out / "grid_nav.bin").write_bytes(nav.tobytes())
    meta = {"origin": [float(xy_min[0]), float(xy_min[1])], "res": GRID_RES,
            "W": W, "H": H, "cam_height": CAM_HEIGHT}
    return meta


def export_navmap(pipe, ds, out_dir: str, max_bg: int = 900_000):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    imap = pipe.imap
    traj = np.stack([ds.vio.pose(s)[:3, 3] for s in ds.stamps[::2]])
    traj_tree = cKDTree(traj[:, :2])

    # ---------- 背景点云 (+ 相对地面高度, 供前端天花板分层) ----------
    vis = imap.bg.visible_mask()
    bg_p = imap.bg.pts.data[vis]
    bg_c = imap.bg.cols.data[vis]
    bg_p, bg_c = _downsample(bg_p, bg_c, max_bg)
    bg_p.astype(np.float32).tofile(out / "bg_xyz.bin")
    bg_c.astype(np.uint8).tofile(out / "bg_rgb.bin")
    _, ni = traj_tree.query(bg_p[:, :2].astype(np.float64), k=1, workers=-1)
    rel_h = bg_p[:, 2] - (traj[ni, 2] - CAM_HEIGHT).astype(np.float32)
    np.clip((rel_h + 1.0) / 0.02, 0, 255).astype(np.uint8).tofile(out / "bg_relh.bin")

    # ---------- 实例 ----------
    inst_meta = []
    ip_list, ic_list, iid_list = [], [], []
    for inst in imap.instances.values():
        if inst.suppressed:
            continue
        if inst.active and inst.n_pts >= 30:
            pts, cols = inst.pts.data, inst.cols.data
        elif not inst.active and inst.ghost_pts is not None:
            pts, cols = inst.ghost_pts, inst.ghost_cols
        elif not inst.active and inst._last_valid_centroid is not None:
            pts = cols = None
        else:
            continue
        cen = inst.centroid
        lab = imap.classes[inst.dominant]
        rec = {"id": inst.id, "label": lab,
               "name": f"{lab.replace(' ', '_')}_{inst.id}",
               "centroid": [round(float(v), 3) for v in cen],
               "status": "active" if inst.active else "disappeared",
               "first_t": round(inst.first_t, 1), "last_t": round(inst.last_seen_t, 1),
               "conf": round(float(inst.post.max()), 3),
               "events": [[round(t, 1), e] for t, e in inst.events],
               "traj": [[round(t, 1)] + [round(float(v), 3) for v in p]
                        for t, p in inst.traj[-40:]]}
        if pts is not None and len(pts):
            step = max(1, len(pts) // 15000)
            p, c = pts[::step], cols[::step]
            lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
            rec["bbox"] = [[round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]]
            rec["n_pts"] = int(len(pts))
            ip_list.append(p.astype(np.float32))
            ic_list.append(c.astype(np.uint8))
            iid_list.append(np.full(len(p), inst.id, dtype=np.uint16))
        else:
            rec["bbox"] = None
            rec["n_pts"] = 0
        inst_meta.append(rec)
    if ip_list:
        np.concatenate(ip_list).tofile(out / "inst_xyz.bin")
        np.concatenate(ic_list).tofile(out / "inst_rgb.bin")
        np.concatenate(iid_list).tofile(out / "inst_id.bin")
    (out / "instances.json").write_text(json.dumps(inst_meta, ensure_ascii=False))

    # ---------- 场景图 ----------
    (out / "graph.json").write_text(json.dumps(
        [[a, p, b] for a, p, b in pipe.graph.edges]))
    last = ds.frame(len(ds) - 1)
    (out / "scene_graph.txt").write_text(
        pipe.graph.serialize(robot_pos=last.T_WC[:3, 3], t_now=last.t_sec))

    # ---------- 机器人轨迹与占据栅格 ----------
    obst_src = [bg_p]
    for inst in imap.instances.values():  # active 实例点参与占据
        if not inst.suppressed and inst.active and inst.n_pts:
            obst_src.append(inst.pts.data[::4])
    occ_meta = build_occupancy(np.concatenate(obst_src).astype(np.float64), traj, out)
    (out / "occupancy.json").write_text(json.dumps(occ_meta))

    robot = {"end_pos": [round(float(v), 3) for v in last.T_WC[:3, 3]],
             "traj": [[round(float(v), 3) for v in p] for p in traj[::4]],
             "t_end": round(last.t_sec, 1)}
    (out / "robot.json").write_text(json.dumps(robot))
    n_ip = sum(len(x) for x in ip_list)
    print(f"navmap exported: bg={len(bg_p)} inst_pts={n_ip} instances={len(inst_meta)} "
          f"grid={occ_meta['W']}x{occ_meta['H']} -> {out}")

"""论文 IV-D-b / V-G: 基于 4D 场景图的导航执行.

流程 (论文): 指令 → VLM 在序列化场景图上消歧 → <answer>目标实例ID(可多个,
顺序执行)</answer> → 实例 3D 质心 X_j 作为 waypoint → 导航栈规划执行.
论文导航栈未展开; 此处按其硬件平台通用做法实现: BEV 占据栅格 + A* 全局规划,
目标点取实例质心邻近的最近自由格 (物体本身占据, 停在其旁).
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import numpy as np


class NavMap:
    def __init__(self, navmap_dir: str):
        d = Path(navmap_dir)
        occ = json.loads((d / "occupancy.json").read_text())
        self.origin = np.array(occ["origin"])
        self.res = occ["res"]
        self.W, self.H = occ["W"], occ["H"]
        self.grid = np.frombuffer((d / "grid_nav.bin").read_bytes(),
                                  dtype=np.uint8).reshape(self.H, self.W).copy()
        self.instances = {r["id"]: r for r in json.loads((d / "instances.json").read_text())}
        self.robot = json.loads((d / "robot.json").read_text())
        self.scene_graph_text = (d / "scene_graph.txt").read_text()
        # 文字标牌 (公司名/门牌号) — 独立挖掘, 运行时合并进实例与场景图
        signs_f = d / "signs.json"
        self.signs = json.loads(signs_f.read_text()) if signs_f.exists() else []
        for s in self.signs:
            self.instances[s["id"]] = s
        if self.signs:
            from .text_signs import signs_to_graph_lines
            self.scene_graph_text += "\n" + signs_to_graph_lines(self.signs)

    # ---------- 坐标 ----------
    def xy2g(self, xy) -> tuple[int, int]:
        g = ((np.asarray(xy) - self.origin) / self.res).astype(int)
        return int(np.clip(g[0], 0, self.W - 1)), int(np.clip(g[1], 0, self.H - 1))

    def g2xy(self, gx: int, gy: int) -> np.ndarray:
        return self.origin + (np.array([gx, gy]) + 0.5) * self.res

    def is_free(self, gx: int, gy: int) -> bool:
        return self.grid[gy, gx] == 0

    # ---------- 目标点: 实例质心 → 邻近可达格 (goal offset) ----------
    def goal_near(self, centroid_xy, max_r: float = 2.2) -> tuple[int, int] | None:
        """环形扩散找目标停靠格: 优先 free, 否则接受 unknown (非障碍)."""
        gx0, gy0 = self.xy2g(centroid_xy)
        if self.is_free(gx0, gy0):
            return gx0, gy0
        rmax = int(max_r / self.res)
        best_unk = None
        for r in range(1, rmax + 1):
            best, bd = None, 1e9
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    x, y = gx0 + dx, gy0 + dy
                    if not (0 <= x < self.W and 0 <= y < self.H):
                        continue
                    v = self.grid[y, x]
                    dd = dx * dx + dy * dy
                    if v == 0 and dd < bd:
                        best, bd = (x, y), dd
                    elif v == 2 and best_unk is None:
                        best_unk = (x, y)
            if best is not None:
                return best
        return best_unk

    # ---------- A* (8 邻域, unknown 可通行但高代价) ----------
    def astar(self, start_xy, goal_g: tuple[int, int], unknown_cost: float = 3.0):
        sg = self.xy2g(start_xy)
        if not self.is_free(*sg):
            near = self.goal_near(start_xy, 1.2)
            if near is None:
                return None
            sg = near
        W, H, grid = self.W, self.H, self.grid
        gx, gy = goal_g
        DIRS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                (1, 1, 1.41421), (1, -1, 1.41421), (-1, 1, 1.41421), (-1, -1, 1.41421)]
        h = lambda x, y: np.hypot(x - gx, y - gy)
        openq = [(h(*sg), 0.0, sg, None)]
        came, costs = {}, {sg: 0.0}
        while openq:
            _, c, cur, par = heapq.heappop(openq)
            if cur in came:
                continue
            came[cur] = par
            if cur == (gx, gy):
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = came[cur]
                return [self.g2xy(*p) for p in path[::-1]]
            x0, y0 = cur
            for dx, dy, w in DIRS:
                x, y = x0 + dx, y0 + dy
                if not (0 <= x < W and 0 <= y < H) or grid[y, x] == 1:
                    continue
                w2 = w * (unknown_cost if grid[y, x] == 2 else 1.0)
                nc = c + w2
                if nc < costs.get((x, y), 1e18):
                    costs[(x, y)] = nc
                    heapq.heappush(openq, (nc + h(x, y), nc, (x, y), cur))
        return None

    @staticmethod
    def simplify(path: list[np.ndarray], eps: float = 0.06) -> list[np.ndarray]:
        """Douglas-Peucker 简化路径."""
        if path is None or len(path) < 3:
            return path
        P = np.stack(path)
        def dp(lo, hi, keep):
            if hi <= lo + 1:
                return
            a, b = P[lo], P[hi]
            ab = b - a
            L = np.linalg.norm(ab) + 1e-9
            d = np.abs(np.cross(ab, P[lo + 1:hi] - a)) / L
            i = int(np.argmax(d))
            if d[i] > eps:
                m = lo + 1 + i
                keep.add(m)
                dp(lo, m, keep)
                dp(m, hi, keep)
        keep = {0, len(P) - 1}
        dp(0, len(P) - 1, keep)
        return [P[i] for i in sorted(keep)]

    # ---------- 多段导航 ----------
    def plan_route(self, start_xy, target_ids: list[int]) -> list[dict]:
        """按序规划多段路径, 返回每段 {target, path, ok}."""
        legs, cur = [], np.asarray(start_xy, dtype=np.float64)
        for tid in target_ids:
            inst = self.instances.get(tid)
            if inst is None:
                legs.append({"target": tid, "ok": False, "reason": "unknown instance"})
                continue
            cen = np.array(inst["centroid"][:2])
            goal = self.goal_near(cen)
            if goal is None:
                legs.append({"target": tid, "ok": False, "reason": "no free space near target"})
                continue
            path = self.astar(cur, goal)
            if path is None:
                legs.append({"target": tid, "ok": False, "reason": "no path"})
                continue
            path = self.simplify(path)
            legs.append({"target": tid, "ok": True, "name": inst["name"],
                         "path": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in path],
                         "goal_xy": [round(float(v), 3) for v in self.g2xy(*goal)],
                         "length": round(float(sum(np.linalg.norm(path[i + 1] - path[i])
                                                   for i in range(len(path) - 1))), 2)})
            cur = path[-1]
        return legs

"""论文 IV-C/IV-D: 时空 4D 场景图 G=(V, E_s, E_t) 与文本序列化.

- 空间边 E_s: 先按质心距离聚类, 对簇内实例对评估类相关几何谓词:
    On(A,B)  ⟺ (z_min^A ≈ z_max^B) ∧ (IoU_xy(B_A,B_B) > γ)
    Under(A,B) = On(B,A);  Beside: 水平距近 ∧ 高度带重叠.
- 时间边 E_t: 实例质心轨迹 + appeared/disappeared/reappeared 事件.
- 序列化 (IV-D-a): schema 前置 + 节点(ID/标签/3D 质心) + 符号关系 + 时间线,
  供 VLM 组合查询; 回答用 <answer>ID</answer> → 3D 质心路点 (IV-D-b).
"""
from __future__ import annotations

import numpy as np

from .instance_map import Instance, InstanceMap


def iou_xy(a_lo, a_hi, b_lo, b_hi) -> float:
    """水平重叠度: inter / area_A (containment).

    论文式写作 IoU_xy(B_A,B_B)>γ; 对 On 关系 (小物体在大支撑面上,
    对称 IoU 恒小) 取 A 的被包含比例才符合谓词语义."""
    x0, y0 = max(a_lo[0], b_lo[0]), max(a_lo[1], b_lo[1])
    x1, y1 = min(a_hi[0], b_hi[0]), min(a_hi[1], b_hi[1])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    aa = (a_hi[0] - a_lo[0]) * (a_hi[1] - a_lo[1])
    return inter / max(aa, 1e-9)


class SceneGraph:
    def __init__(self, cfg: dict, imap: InstanceMap):
        self.cfg = cfg["graph"]
        self.imap = imap
        self.edges: list[tuple[int, str, int]] = []  # (id_A, predicate, id_B)

    def _nodes(self) -> list[Instance]:
        """active 需有足够点; disappeared 只要有最后已知位置就保留 (4D 时空记忆)."""
        out = []
        for i in self.imap.instances.values():
            if i.suppressed:
                continue
            if i.active and i.n_pts >= 30:
                out.append(i)
            elif not i.active and (i.n_pts >= 10 or i._last_valid_centroid is not None):
                out.append(i)
        return out

    def rebuild(self):
        """空间边: 质心距聚类 → 簇内谓词判定 (论文实时构建方式)."""
        nodes = [n for n in self._nodes() if n.active]
        self.edges = []
        if len(nodes) < 2:
            return
        C = np.stack([n.centroid for n in nodes])
        boxes = [n.bbox for n in nodes]
        c = self.cfg
        beside_cand: list[list[tuple[float, int]]] = [[] for _ in nodes]
        for i in range(len(nodes)):
            for j in range(len(nodes)):
                if i == j:
                    continue
                dxy = np.linalg.norm(C[i, :2] - C[j, :2])
                if dxy > c["cluster_dist"]:
                    continue
                (alo, ahi), (blo, bhi) = boxes[i], boxes[j]
                # On(A,B): A 底面贴 B 顶面 且水平投影重叠
                if (abs(alo[2] - bhi[2]) < c["on_dz"]
                        and iou_xy(alo, ahi, blo, bhi) > c["on_iou_xy"]
                        and C[i, 2] > C[j, 2]):
                    self.edges.append((nodes[i].id, "on", nodes[j].id))
                elif i < j and dxy < c["beside_dxy"] and abs(C[i, 2] - C[j, 2]) < c["beside_dz"]:
                    beside_cand[i].append((dxy, j))  # 对称, 只存一次
        # beside 每实例限最近 top-k (稠密场景防全连)
        k = int(c.get("beside_topk", 3))
        deg = {i: 0 for i in range(len(nodes))}
        pairs = sorted((d, i, j) for i in range(len(nodes)) for d, j in beside_cand[i])
        on_pairs = {(a, b) for a, p, b in self.edges if p == "on"}
        for d, i, j in pairs:
            a, b = nodes[i].id, nodes[j].id
            if deg[i] >= k or deg[j] >= k or (a, b) in on_pairs or (b, a) in on_pairs:
                continue
            self.edges.append((a, "beside", b))
            deg[i] += 1
            deg[j] += 1

    # ---------- IV-D-a: 时空序列化 ----------
    def serialize(self, robot_pos: np.ndarray | None = None, t_now: float = 0.0) -> str:
        L: list[str] = []
        L.append("# 4D Scene Graph (SuperSemanticMap)")
        L.append("# Schema: NODE <instance_id> <label> center=(x,y,z) status=<active|disappeared> "
                 "first_seen=<t> last_seen=<t>")
        L.append("#         EDGE <id_A> <relation> <id_B>   (spatial, current time)")
        L.append("#         EVENT t=<sec> <instance> <appeared|disappeared|reappeared>")
        L.append("# Coordinate frame: world, z-up, meters. t in seconds from sequence start.")
        if robot_pos is not None:
            L.append(f"ROBOT center=({robot_pos[0]:.2f},{robot_pos[1]:.2f},{robot_pos[2]:.2f}) t={t_now:.1f}")
        name = {}
        for inst in sorted(self._nodes(), key=lambda x: x.id):
            lab = self.imap.classes[inst.dominant].replace(" ", "_")
            name[inst.id] = f"{lab}_{inst.id}"
            c = inst.centroid
            L.append(f"NODE {name[inst.id]} {lab} center=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f}) "
                     f"status={'active' if inst.active else 'disappeared'} "
                     f"first_seen={inst.first_t:.1f} last_seen={inst.last_seen_t:.1f} "
                     f"confidence={inst.post.max():.2f}")
        for a, p, b in self.edges:
            if a in name and b in name:
                L.append(f"EDGE {name[a]} {p} {name[b]}")
        for t, iid, lab, ev in self.imap.change_log:
            if ev in ("appeared", "disappeared", "reappeared") and iid in name:
                L.append(f"EVENT t={t:.1f} {name[iid]} {ev}")
        return "\n".join(L)

    def resolve_answer(self, answer_id: str) -> np.ndarray | None:
        """<answer>label_id</answer> → 实例 3D 质心 (导航路点)."""
        try:
            iid = int(answer_id.strip().split("_")[-1])
        except ValueError:
            return None
        inst = self.imap.instances.get(iid)
        return None if inst is None else inst.centroid

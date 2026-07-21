"""从已导出的 navmap 数据重建占据栅格 (调参迭代用, 无需重跑建图)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap import nav_export
from supersemanticmap.nav_export import build_occupancy

out = Path("/home/jx/codes/SuperSemanticMap/outputs/navmap")
bg = np.fromfile(out / "bg_xyz.bin", dtype=np.float32).reshape(-1, 3).astype(np.float64)
inst_p = np.fromfile(out / "inst_xyz.bin", dtype=np.float32).reshape(-1, 3).astype(np.float64)
inst_id = np.fromfile(out / "inst_id.bin", dtype=np.uint16)
insts = {r["id"]: r for r in json.loads((out / "instances.json").read_text())}
active_ids = {i for i, r in insts.items() if r["status"] == "active"}
inst_active = inst_p[np.isin(inst_id, list(active_ids))]
traj = np.array(json.loads((out / "robot.json").read_text())["traj"], dtype=np.float64)

meta = build_occupancy(np.concatenate([bg, inst_active]), traj, out)
(out / "occupancy.json").write_text(json.dumps(meta))
g = np.frombuffer((out / "grid_nav.bin").read_bytes(), dtype=np.uint8)
print(f"rebuilt {meta['W']}x{meta['H']} free={np.mean(g==0):.2%} obst={np.mean(g==1):.2%} unknown={np.mean(g==2):.2%}")

"""区域后处理: 合并被 VLM 逐帧切碎的走廊段 (相邻同为走廊类 → 并成长走廊).
房间类保持不动 (避免误并相邻独立房间). 连接边同步重定向去重."""
import json
import sys
from pathlib import Path

import numpy as np

CORRIDOR_KW = ("走廊", "过道", "门厅", "前室", "电梯", "大堂", "大厅", "通道", "厅", "入口")
VOXEL = 0.18
f = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/jx/codes/SuperSemanticMap/outputs/navmap/regions.json")
data = json.loads(f.read_text())


def coarse(r):
    s = r["name"] + r.get("kind", "") + r.get("type_zh", "")
    return "c" if any(k in s for k in CORRIDOR_KW) else "r"


def cells_near(a, b, thr=0.55):
    """两区域是否有 cell 间距 < thr (贴合真实相邻, 不靠 bbox 粗判)."""
    ca = np.array(a["cells"]); cb = np.array(b["cells"])
    # 粗筛 bbox 膨胀相交
    if (a["bbox"][1][0] + thr < b["bbox"][0][0] or b["bbox"][1][0] + thr < a["bbox"][0][0]
            or a["bbox"][1][1] + thr < b["bbox"][0][1] or b["bbox"][1][1] + thr < a["bbox"][0][1]):
        return False
    sb = {(round(x / VOXEL), round(y / VOXEL)) for x, y in cb}
    rr = int(thr / VOXEL) + 1
    for x, y in ca:
        gx, gy = round(x / VOXEL), round(y / VOXEL)
        for dx in range(-rr, rr + 1):
            for dy in range(-rr, rr + 1):
                if (gx + dx, gy + dy) in sb:
                    return True
    return False


regions = {r["id"]: r for r in data["regions"]}
merged = True
while merged:
    merged = False
    ids = list(regions)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = regions.get(ids[i]), regions.get(ids[j])
            if not a or not b or coarse(a) != "c" or coarse(b) != "c":
                continue
            if not cells_near(a, b):
                continue
            big = a if len(a["cells"]) >= len(b["cells"]) else b
            a["cells"] += b["cells"]
            seen = {m["id"] for m in a["members"]}
            a["members"] += [m for m in b["members"] if m["id"] not in seen]
            for k in ("name", "type_zh", "kind", "summary", "shape", "color"):
                a[k] = big[k]
            arr = np.array(a["cells"])
            a["bbox"] = [arr.min(0).tolist(), arr.max(0).tolist()]
            a["size_m"] = [round(a["bbox"][1][0] - a["bbox"][0][0], 1), round(a["bbox"][1][1] - a["bbox"][0][1], 1)]
            a["area_m2"] = round(len(set(map(tuple, a["cells"]))) * VOXEL ** 2, 1)
            for c in data["connections"]:
                if c["a"] == ids[j]: c["a"] = ids[i]
                if c["b"] == ids[j]: c["b"] = ids[i]
            del regions[ids[j]]
            merged = True
            break
        if merged:
            break

# 连接去自环 + 去重
seen, conns = set(), []
for c in data["connections"]:
    if c["a"] == c["b"] or c["a"] not in regions or c["b"] not in regions:
        continue
    k = tuple(sorted([c["a"], c["b"]]))
    if k not in seen:
        seen.add(k); conns.append(c)
data["regions"] = list(regions.values())
data["connections"] = conns
f.write_text(json.dumps(data, ensure_ascii=False, indent=1))
print(f"合并后: {len(data['regions'])} 区域, {len(data['connections'])} 连接")
for r in sorted(data["regions"], key=lambda x: -x["area_m2"]):
    print(f'  「{r["name"]}」{r["size_m"][0]}×{r["size_m"][1]}m {r["area_m2"]}㎡ {len(r["members"])}实例')

"""区域生长: 沿建图轨迹用 Qwen VLM 判定空间区域 → outputs/navmap/regions.json.
复用建图帧+VIO 位姿+实例(含文字标牌), 离线运行 (不改建图主循环)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.dataset import Insight9Dataset
from supersemanticmap.vlm_region import RegionGrowingEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/jx/codes/SuperSemanticMap/config/supersemanticmap.yaml")
    ap.add_argument("--stride", type=int, default=3, help="建图帧再采样 (省 VLM 调用)")
    ap.add_argument("--out", default="/home/jx/codes/SuperSemanticMap/outputs/navmap/regions.json")
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ds = Insight9Dataset(cfg["data"]["bag"], cfg["data"]["cache"],
                         img_long_side=cfg["data"]["img_long_side"],
                         stride=cfg["data"]["map_stride"])
    navmap = Path(args.out).parent
    instances = json.loads((navmap / "instances.json").read_text())
    signs = json.loads((navmap / "signs.json").read_text()) if (navmap / "signs.json").exists() else []
    instances = instances + signs   # 标牌也参与归属/命名

    stamps = ds.stamps[::args.stride]
    if args.end:
        stamps = stamps[:args.end]
    poses_xy = [ds.vio.pose(s)[:3, 3][:2] for s in stamps]
    print(f"区域生长: {len(stamps)} 关键帧, {len(instances)} 实例(含标牌)")

    eng = RegionGrowingEngine(ds, instances, cfg)
    eng.run(stamps, poses_xy)
    result = json.loads(json.dumps(eng.export()))   # 深拷贝去 numpy

    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"\n{len(result['regions'])} 区域, {len(result['connections'])} 连接 → {args.out}")
    for r in result["regions"]:
        print(f"  R{r['id']} 「{r['name']}」({r['type_zh'] or r['kind']}) "
              f"{r['size_m'][0]}×{r['size_m'][1]}m {r['n_frames']}帧 {len(r['members'])}实例")
        print(f"     {r['summary']}")
    for c in result["connections"]:
        ra = next((x['name'] for x in result['regions'] if x['id'] == c['a']), c['a'])
        rb = next((x['name'] for x in result['regions'] if x['id'] == c['b']), c['b'])
        print(f"  连接: {ra} ←[{c['portal_label']}]→ {rb}  ({c['reason']})")


if __name__ == "__main__":
    main()

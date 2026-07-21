"""挖掘文字标牌 → outputs/navmap/signs.json (可独立于建图运行, 复用深度缓存)."""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.dataset import Insight9Dataset
from supersemanticmap.text_signs import SignMiner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/jx/codes/SuperSemanticMap/config/supersemanticmap.yaml")
    ap.add_argument("--sample-every", type=int, default=6)
    ap.add_argument("--out", default="/home/jx/codes/SuperSemanticMap/outputs/navmap/signs.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ds = Insight9Dataset(cfg["data"]["bag"], cfg["data"]["cache"],
                         img_long_side=cfg["data"]["img_long_side"],
                         stride=cfg["data"]["map_stride"])
    ds.calibrate()
    miner = SignMiner(ds)
    signs = miner.mine(sample_every=args.sample_every)
    Path(args.out).write_text(json.dumps(signs, ensure_ascii=False, indent=1))
    print(f"\n{len(signs)} signs → {args.out}")
    for s in signs:
        print(f'  [{s["n_obs"]:2d}obs conf{s["conf"]:.2f}] "{s["text"]}" @ '
              f'({s["centroid"][0]:.1f},{s["centroid"][1]:.1f},{s["centroid"][2]:.1f})')


if __name__ == "__main__":
    main()

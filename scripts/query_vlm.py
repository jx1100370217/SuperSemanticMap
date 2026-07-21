"""VLN 语言查询演示: 加载 scene_graph.txt → VLM 接地 → 3D 路点."""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.vlm import VLMGrounder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instruction", nargs="+")
    ap.add_argument("--config", default="/home/jx/codes/SuperSemanticMap/config/supersemanticmap.yaml")
    ap.add_argument("--graph", default="/home/jx/codes/SuperSemanticMap/outputs/scene_graph.txt")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    sg_text = Path(args.graph).read_text()
    g = VLMGrounder(cfg)
    instruction = " ".join(args.instruction)
    print(f"指令: {instruction}\n")
    out = g.query(sg_text, instruction)
    print(out["raw"])
    print(f"\n=> answer_id: {out['answer_id']}")
    if out["answer_id"]:
        for line in sg_text.splitlines():
            if line.startswith(f"NODE {out['answer_id']} "):
                print(f"=> waypoint from graph: {line}")
                break


if __name__ == "__main__":
    main()

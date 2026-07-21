"""跑 SuperSemanticMap 全管线并输出 .rrd 可视化与场景图文本."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.dataset import Insight9Dataset
from supersemanticmap.pipeline import SuperSemanticMapPipeline
from supersemanticmap.viz_rerun import RerunViz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/jx/codes/SuperSemanticMap/config/supersemanticmap.yaml")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", default="/home/jx/codes/SuperSemanticMap/outputs/supersemanticmap.rrd")
    ap.add_argument("--no-viz", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ds = Insight9Dataset(cfg["data"]["bag"], cfg["data"]["cache"],
                         img_long_side=cfg["data"]["img_long_side"],
                         stride=cfg["data"]["map_stride"])
    fov = ds.calibrate()
    print(f"frames={len(ds)} fov_x={fov:.2f}deg  span={ds.stamps[-1]/1e9 - ds.stamps[0]/1e9:.0f}s")

    viz = None if args.no_viz else RerunViz(args.out)
    pipe = SuperSemanticMapPipeline(cfg, ds, viz=viz)
    t0 = time.time()
    pipe.run(start=args.start, end=args.end)
    wall = time.time() - t0

    if viz is not None:
        last = ds.frame(min((args.end or len(ds)) - 1, len(ds) - 1))
        viz.finalize(pipe, last.t_sec)

    print("\n== timing =="); print(pipe.timing_report())
    n_act = sum(1 for x in pipe.imap.instances.values() if x.active and not x.suppressed)
    n_sup = sum(1 for x in pipe.imap.instances.values() if x.suppressed)
    print(f"\n== map == wall={wall:.0f}s instances: total={len(pipe.imap.instances)} "
          f"active={n_act} suppressed={n_sup} bg_pts={pipe.imap.bg.pts.n/1e6:.2f}M")
    print(f"change events: {len([e for e in pipe.imap.change_log if e[3]!='suppressed'])}")

    out_dir = Path(args.out).parent
    sg = pipe.graph.serialize(robot_pos=last.T_WC[:3, 3] if not args.no_viz else None,
                              t_now=last.t_sec if not args.no_viz else 0.0)
    (out_dir / "scene_graph.txt").write_text(sg)
    ev = "\n".join(f"t={t:7.1f}s  {lab}_{iid:<4d} {evn}" for t, iid, lab, evn in pipe.imap.change_log)
    (out_dir / "change_log.txt").write_text(ev)
    print(f"\nscene_graph.txt / change_log.txt / {Path(args.out).name} written to {out_dir}")

    from supersemanticmap.nav_export import export_navmap
    export_navmap(pipe, ds, str(out_dir / "navmap"))


if __name__ == "__main__":
    main()

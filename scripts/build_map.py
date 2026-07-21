"""交互建图: 指定数据路径+地图名, 建图(实时快照) → 导出 navmap → 区域生长.
供后端建图控制调用. 全过程往 --live-dir 写进度快照 (前端轮询增量渲染)."""
import argparse
import json
import signal
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.dataset import Insight9Dataset
from supersemanticmap.pipeline import SuperSemanticMapPipeline
from supersemanticmap.nav_export import export_navmap


def stage(live, name, pct):
    (Path(live) / "stage.json").write_text(json.dumps({"stage": name, "pct": pct, "t": time.time()}))


def crop_signs(ds, signs, nav):
    """用标牌最高置信 OCR 观测的帧+box crop 出观测图 (标牌真实被看到处, 画框标出)."""
    import cv2
    crops = Path(nav) / "sign_crops"; crops.mkdir(exist_ok=True)
    for s in signs:
        stamp, box = s.get("best_stamp"), s.get("best_box")
        if not stamp or not box:
            continue
        img = cv2.imread(str(ds.bag / f"all_images/front_1/{stamp}.jpg"))
        if img is None:
            continue
        H4, W4 = img.shape[:2]
        bx0, by0, bx1, by1 = box
        pad = 0.45 * max(bx1 - bx0, by1 - by0, 90)
        x0, y0 = int(max(0, bx0 - pad)), int(max(0, by0 - pad))
        x1, y1 = int(min(W4, bx1 + pad)), int(min(H4, by1 + pad))
        crop = img[y0:y1, x0:x1].copy()
        cv2.rectangle(crop, (int(bx0 - x0), int(by0 - y0)), (int(bx1 - x0), int(by1 - y0)), (0, 210, 255), 4)
        h, w = crop.shape[:2]; sc = 420 / max(w, 1)
        cv2.imwrite(str(crops / f"{s['id']}.jpg"), cv2.resize(crop, (int(w * sc), int(h * sc))), [cv2.IMWRITE_JPEG_QUALITY, 82])
        s["crop"] = f"sign_crops/{s['id']}.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/jx/codes/SuperSemanticMap/config/supersemanticmap.yaml")
    ap.add_argument("--bag", required=True, help="原始建图数据路径")
    ap.add_argument("--map-name", required=True)
    ap.add_argument("--out-root", default="/home/jx/codes/SuperSemanticMap/outputs/maps")
    ap.add_argument("--live-dir", required=True)
    ap.add_argument("--regions", action="store_true", help="建图后跑区域生长")
    ap.add_argument("--end", type=int, default=None, help="限制帧数(测试)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg["data"]["bag"] = args.bag
    out = Path(args.out_root) / args.map_name
    (out / "navmap").mkdir(parents=True, exist_ok=True)
    live = Path(args.live_dir); live.mkdir(parents=True, exist_ok=True)
    # 每张地图独立深度缓存
    cache = out / "depth_cache"

    stage(live, "加载数据 + 标定内参", 2)
    ds = Insight9Dataset(args.bag, str(cache), img_long_side=cfg["data"]["img_long_side"],
                         stride=cfg["data"]["map_stride"])
    fov = ds.calibrate()
    print(f"frames={len(ds)} fov={fov:.1f}", flush=True)

    stage(live, "增量建图 (实例 + 区域生长 + OCR + 实例描述 同步进行)", 5)
    from supersemanticmap.online import OnlineWorkers
    online = OnlineWorkers(ds, cfg, str(live), str(out / "navmap"))
    pipe = SuperSemanticMapPipeline(cfg, ds, viz=None)
    pipe.online = online
    # 优雅停止: 收到 SIGTERM(前端「停止」) 置标志, run 下一帧 break 后照常收尾导出部分地图
    signal.signal(signal.SIGTERM, lambda *_: setattr(pipe, "request_stop", True))
    pipe.run(end=args.end, live_dir=str(live), snapshot_every=25)
    stopped = pipe.request_stop

    stage(live, "已停止, 导出部分地图" if stopped else "导出地图 + 标牌聚类/目的地过滤", 84)
    last = ds.frame(pipe.last_i if pipe.last_i >= 0 else 0)   # 停止时用实际建到的最后一帧
    (out / "navmap" / "scene_graph.txt").write_text(
        pipe.graph.serialize(robot_pos=last.T_WC[:3, 3], t_now=last.t_sec))
    export_navmap(pipe, ds, str(out / "navmap"))
    nav = out / "navmap"
    instances = json.loads((nav / "instances.json").read_text())
    # 标牌: 统一用在线逐帧增量(每2帧, 对齐离线密度)累积的 OCR 观测聚类 — 完成/停止一致, 免全量重挖
    from supersemanticmap.text_signs import SignMiner
    miner = SignMiner.__new__(SignMiner)
    signs = miner._to_dicts(miner._cluster(list(online.sign_obs)))
    (nav / "signs.json").write_text(json.dumps(signs, ensure_ascii=False, indent=1))
    import subprocess
    subprocess.run([sys.executable, str(Path(__file__).parent / "finalize_signs.py"), str(nav / "signs.json")], check=False)
    signs = json.loads((nav / "signs.json").read_text())
    crop_signs(ds, signs, nav)   # 反查每个标牌的观测图
    (nav / "signs.json").write_text(json.dumps(signs, ensure_ascii=False, indent=1))

    stage(live, "收尾: 区域命名归属 / 实例描述归属", 92)
    _, regions, desc = online.finalize(instances, ext_signs=signs, fast=stopped)
    (nav / "regions.json").write_text(json.dumps(regions, ensure_ascii=False, indent=1))
    (nav / "inst_desc.json").write_text(json.dumps(desc, ensure_ascii=False, indent=1))

    # 设为当前地图: outputs/navmap 软链接 → 本地图 (导航/管理 tab 读它)
    import shutil
    cur = Path(args.out_root).parent / "navmap"
    if cur.is_symlink():
        cur.unlink()
    elif cur.exists():
        shutil.rmtree(cur)
    cur.symlink_to(nav.resolve(), target_is_directory=True)

    stage(live, "已停止 (部分地图已就绪)" if stopped else "完成", 100)
    (live / "done.json").write_text(json.dumps(
        {"ok": True, "out": str(nav), "map_name": args.map_name, "stopped": stopped,
         "frames_built": pipe.last_i + 1}))
    print(f"{'STOPPED' if stopped else 'DONE'} {nav} (built {pipe.last_i + 1} frames)", flush=True)


if __name__ == "__main__":
    main()

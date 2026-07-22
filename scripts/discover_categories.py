"""全帧类别发现: 用 Qwen3.5 VLM 逐帧列出 front_1 中的实体物体类别，聚合频次。
覆盖 28 楼(办公室) + 1 楼(大堂+室外广场) 全部帧，为 GDINO prompt 列表提供依据。
用法: discover_categories.py [--limit N] [--workers 16]"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import yaml

ROOT = Path("/home/jx/codes/SuperSemanticMap")
sys.path.insert(0, str(ROOT))
from supersemanticmap.vlm_region import QwenVL

cfg = yaml.safe_load(open(ROOT / "config/supersemanticmap.yaml"))
BAGS = {
    "28F": "/home/jx/datas/0709/20260709_085938/YR-ROBOT-1421823017780_20260709_085938",
    "1F": "/home/jx/datas/0709/20260709_090907/YR-ROBOT-1421823017780_20260709_090907",
}
qwen = QwenVL(cfg["vlm"]["base_url"], cfg["vlm"]["model"])
SCHEMA = {"type": "object", "properties": {
    "objects": {"type": "array", "items": {"type": "string"}}}, "required": ["objects"]}
PROMPT = (
    "列出这张室内/室外图片中所有**独立实体物体**的类别(家具/办公设备/电器/柜子/"
    "车辆/植物/标识牌/设施等，可作为机器人导航的地标或障碍物)。"
    "排除墙面/地面/天花板/窗户/玻璃幕墙/天空/道路 等纯背景与建筑结构。"
    "每类用**简短英文单数类别名**(如 reception desk, parcel locker, scooter, "
    "vending machine, potted plant)。只输出 JSON。")


def task(args):
    site, path = args
    img = cv2.imread(path)
    if img is None:
        return site, []
    h, w = img.shape[:2]
    s = 1024 / max(h, w)
    rgb = cv2.cvtColor(cv2.resize(img, (int(w * s), int(h * s))), cv2.COLOR_BGR2RGB)
    try:
        r = qwen.chat([rgb], PROMPT, SCHEMA, timeout=90)
        return site, [o.strip().lower() for o in r.get("objects", []) if o.strip()]
    except Exception:
        return site, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    jobs = []
    for site, bag in BAGS.items():
        for f in sorted((Path(bag) / "all_images/front_1").glob("*.jpg")):
            jobs.append((site, str(f)))
    if args.limit:
        jobs = jobs[:args.limit // 2] + jobs[-args.limit // 2:]
    print(f"总帧数: {len(jobs)}  workers={args.workers}", flush=True)

    cnt = Counter()
    site_cnt = {"28F": Counter(), "1F": Counter()}
    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for site, objs in ex.map(task, jobs):
            cnt.update(objs)
            site_cnt[site].update(objs)
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(jobs)}  已发现 {len(cnt)} 类", flush=True)

    out = ROOT / "outputs/category_discovery.txt"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        f.write(f"# 全帧类别发现 (共 {len(jobs)} 帧, {len(cnt)} 类)\n")
        f.write(f"# {'频次':>6} {'类别':<28} 28F / 1F\n")
        for c, n in cnt.most_common():
            f.write(f"{n:7d}  {c:<28} {site_cnt['28F'][c]} / {site_cnt['1F'][c]}\n")
    print(f"\n=== 写入 {out} ({len(cnt)} 类) ===", flush=True)
    for c, n in cnt.most_common(70):
        print(f"{n:6d}  {c:<28} 28F:{site_cnt['28F'][c]} 1F:{site_cnt['1F'][c]}", flush=True)


if __name__ == "__main__":
    main()

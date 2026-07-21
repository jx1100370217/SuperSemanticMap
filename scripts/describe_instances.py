"""为每个实例生成: 代表观测图(带框 crop) + Qwen3.5 空间描述.
反查实例质心投影最居中/最近的建图帧作代表观测, crop 出实例(画框标出),
调 Qwen 描述该实例是什么/所处空间/位置/周边关系.
输出 navmap/inst_crops/{id}.jpg + navmap/inst_desc.json (离线, 不重新建图)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.dataset import Insight9Dataset
from supersemanticmap.vlm_region import QwenVL

DESC_SCHEMA = {"type": "object", "properties": {
    "what": {"type": "string", "maxLength": 40},
    "space": {"type": "string", "maxLength": 40},
    "position": {"type": "string", "maxLength": 60},
    "surroundings": {"type": "string", "maxLength": 90}},
    "required": ["what", "space", "position", "surroundings"]}

DESC_PROMPT = """图中黄框标出的是机器人建图时观测到的一个物体(类别:{label}{region})。请用中文简洁描述:
- what: 框内物体是什么(结合画面确认)
- space: 它所处的空间环境(如开放办公区/走廊/电梯厅/独立办公室)
- position: 它在该空间中的大致位置(如靠墙/中央/窗边/门口)
- surroundings: 周边相邻有什么物体或与之的关系
只输出 JSON。"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/jx/codes/SuperSemanticMap/config/supersemanticmap.yaml")
    ap.add_argument("--stride", type=int, default=2, help="反查采样建图帧步长")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个实例(测试)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ds = Insight9Dataset(cfg["data"]["bag"], cfg["data"]["cache"],
                         img_long_side=cfg["data"]["img_long_side"], stride=cfg["data"]["map_stride"])
    fov = ds.calibrate()
    navmap = Path("/home/jx/codes/SuperSemanticMap/outputs/navmap")
    crops = navmap / "inst_crops"; crops.mkdir(exist_ok=True)
    insts = json.loads((navmap / "instances.json").read_text())
    regions = json.loads((navmap / "regions.json").read_text()) if (navmap / "regions.json").exists() else {"inst_region": {}, "regions": []}
    rid2name = {r["id"]: r["name"] for r in regions.get("regions", [])}
    inst_region = regions.get("inst_region", {})
    qwen = QwenVL(cfg["vlm"]["base_url"], cfg["vlm"]["model"])

    # 预计算所有建图帧相机外参 (world<-cam 的逆)
    stamps = ds.stamps[::args.stride]
    Tcw_R, Tcw_t = [], []
    for s in stamps:
        T = np.linalg.inv(ds.pose_cam(s))
        Tcw_R.append(T[:3, :3]); Tcw_t.append(T[:3, 3])
    Tcw_R = np.array(Tcw_R); Tcw_t = np.array(Tcw_t)   # (N,3,3),(N,3)
    W4, H4 = 3840, 2160
    fx = W4 / (2 * np.tan(np.radians(fov) / 2)); cxp, cyp = W4 / 2, H4 / 2
    diag = np.hypot(cxp, cyp)

    out = {}
    done = 0
    for inst in insts:
        cen = np.array(inst["centroid"], dtype=float)
        pc = Tcw_R @ cen + Tcw_t
        z = pc[:, 2]
        u = pc[:, 0] / z * fx + cxp; v = pc[:, 1] / z * fx + cyp
        valid = (z > 0.4) & (z < 6.5) & (u > 40) & (u < W4 - 40) & (v > 40) & (v < H4 - 40)
        if not valid.any():
            continue
        score = np.where(valid, (1 - np.hypot(u - cxp, v - cyp) / diag) / z, -1)
        bi = int(np.argmax(score))
        if score[bi] <= 0:
            continue
        stamp = stamps[bi]
        img = cv2.imread(str(ds.bag / f"all_images/front_1/{stamp}.jpg"))
        if img is None:
            continue
        # 实例 bbox 投影 → crop 区域
        R, t = Tcw_R[bi], Tcw_t[bi]
        if inst.get("bbox"):
            lo, hi = inst["bbox"]
            corners = np.array([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for zz in (lo[2], hi[2])])
            pcc = corners @ R.T + t
            m = pcc[:, 2] > 0.1
            uu = pcc[m, 0] / pcc[m, 2] * fx + cxp; vv = pcc[m, 1] / pcc[m, 2] * fx + cyp
            bx0, by0, bx1, by1 = uu.min(), vv.min(), uu.max(), vv.max()
        else:
            s = 180 * 2.5 / z[bi]
            bx0, by0, bx1, by1 = u[bi] - s, v[bi] - s, u[bi] + s, v[bi] + s
        # crop 区域 (框 + padding)
        pad = 0.4 * max(bx1 - bx0, by1 - by0, 80)
        cx0 = int(max(0, bx0 - pad)); cy0 = int(max(0, by0 - pad))
        cx1 = int(min(W4, bx1 + pad)); cy1 = int(min(H4, by1 + pad))
        crop = img[cy0:cy1, cx0:cx1].copy()
        # 画黄框标出实例
        cv2.rectangle(crop, (int(bx0 - cx0), int(by0 - cy0)), (int(bx1 - cx0), int(by1 - cy0)), (0, 210, 255), 4)
        # resize 到宽 ~420
        h, w = crop.shape[:2]
        sc = 420 / max(w, 1)
        crop_disp = cv2.resize(crop, (int(w * sc), int(h * sc)))
        cv2.imwrite(str(crops / f"{inst['id']}.jpg"), crop_disp, [cv2.IMWRITE_JPEG_QUALITY, 82])
        # Qwen 描述 (crop 送原始 crop 更清晰)
        rid = inst_region.get(str(inst["id"]), inst_region.get(inst["id"], -1))
        rname = f", 位于「{rid2name.get(rid)}」" if rid2name.get(rid) else ""
        prompt = DESC_PROMPT.format(label=inst["label"], region=rname)
        try:
            d = qwen.chat([crop], prompt, DESC_SCHEMA, timeout=60)
        except Exception as e:
            d = {"what": inst["label"], "space": "", "position": "", "surroundings": f"(描述失败:{e})"}
        out[inst["id"]] = {"id": inst["id"], "label": inst["label"], "name": inst.get("name"),
                           "crop": f"inst_crops/{inst['id']}.jpg", "best_t": round((stamp - ds.t0_ns) / 1e9, 1),
                           "region": rid2name.get(rid, ""), "desc": d}
        done += 1
        if done % 20 == 0:
            print(f"  {done} 实例已描述", flush=True)
        if args.limit and done >= args.limit:
            break
    (navmap / "inst_desc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n{done} 实例 → inst_crops/ + inst_desc.json")
    for k in list(out)[:4]:
        d = out[k]["desc"]
        print(f'  {out[k]["label"]}#{k}: {d["what"]} | {d["space"]} | {d["position"]} | {d["surroundings"]}')


if __name__ == "__main__":
    main()

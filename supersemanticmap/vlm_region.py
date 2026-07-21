"""区域生长: VLM 逐帧判定"空间身份连续性" → 房间/走廊区域 + 连接实例(出入口).

参考 LiveSemMap mast3r_slam/vlm_region. 核心思想: 区域边界不靠几何切分, 而是
每关键帧问 Qwen(前视图 + 活动区域上下文 + 历史区域) "是否还在同一物理空间";
据此生长/切换/回访区域. 区域切换点 = 连接实例(门/电梯出入口). 区域关闭时 Qwen 命名.

适配 SuperSemanticMap: 只有 front_1 单目(无 4 环视), 用前视 4K 图; 离线跑建图帧序列.
调 L40 Qwen3.5-35B VLM (8299, guided json + enable_thinking=False + 绕代理).
"""
from __future__ import annotations

import base64
import json
import threading
import urllib.request
from collections import Counter

import cv2
import numpy as np

VOTE_VOXEL = 0.18       # 足迹投票网格 (m)
CAM_DISK_R = 0.5        # 相机圆盘半径 (无实例区域也有带宽)
JUDGE_THIN = 0.45       # 相机位移 < 此值跳过 VLM (省调用)
RETURN_CONFIRM_M = 3.5  # 回访几何确认: 相机需贴近历史区域足迹
CORRIDOR_KW = ("走廊", "过道", "门厅", "前室", "电梯", "大堂", "大厅", "通道", "厅")

JUDGE_SCHEMA = {"type": "object", "properties": {
    "same_space": {"type": "boolean"},
    "returned_region": {"type": "integer"},
    "space_kind": {"type": "string", "maxLength": 16},
    "shape": {"type": "string", "maxLength": 16},
    "space_summary": {"type": "string", "maxLength": 90},
    "my_position": {"type": "string", "maxLength": 48},
    "exit_reason": {"type": "string", "maxLength": 48}},
    "required": ["same_space", "returned_region", "space_kind", "shape",
                 "space_summary", "my_position", "exit_reason"]}

JUDGE_PROMPT = """你是建图机器人的空间区域判定员。图1是机器人前视高清画面。机器人在楼内持续移动, 你要判断它当前身处哪个空间区域。

【活动区域】(机器人此前所在的空间):
{cur_ctx}

【近期经过的历史区域】(id: 描述):
{hist_ctx}

请判断:
1. same_space: 当前所见是否**仍在活动区域那个物理空间内**? 同一空间内移动/转身/换位置只要没穿出围合边界(墙/门/隔断)都算 true; 已穿过门/门洞/玻璃门, 或空间结构明显换了(如从开阔办公区进入狭长走廊)为 false。
2. returned_region: 若 same_space=false, 当前所见是否就是历史区域某一个(走回老地方, 画面吻合)-> 填该行 R 后的数字编号(列表按距离排序); 不是或 same_space=true 填 -1。
3. space_kind: 空间类型, 简短中文词组(不限词表, 如"开放办公区""电梯厅""景观走廊"); shape: 平面形状(如"长方形""狭长""L形")。
4. space_summary: 空间身份描述(60字内): 只写稳定特征——形状、围合方式(墙/玻璃隔断/落地窗)、功能(工位/会议桌/电梯门)、显著标识(公司名/门牌/绿植墙), 不写人员/光照。
5. my_position: 机器人在该空间内的大致位置与朝向。
6. exit_reason: same_space=false 时一句话说明变化(如"穿过玻璃门进入走廊"); true 时空串。

判定原则: 空间身份看围合结构不看家具角度; 长走廊拐弯仍是同一走廊除非穿过门; 开放办公区内部穿行不算离开。只输出 JSON。"""

NAME_SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string", "maxLength": 24},
    "room_type": {"type": "string", "maxLength": 12},
    "summary": {"type": "string", "maxLength": 100}},
    "required": ["name", "room_type", "summary"]}

NAME_PROMPT = """机器人刚走完一个空间区域, 现在为它取名。信息如下:
- 区域内逐帧空间描述采样:
{summaries}
- 该区域内的物体实例(类别与数量): {objects}
- 读到的文字标识(门牌/公司名, 可能为空): {signage}
- 随附 {n_img} 张该区域代表画面

命名规则:
1. 有专属名称(公司名/门牌号)必须用(可联合, 如"2807-PHYMI办公区");
2. 否则"特征+功能"式(如"落地窗开放办公区""电梯厅走廊");
3. 2-12 字, 不带方位词; room_type 用简短中文房型词; summary 一句话概括该区域的形状/围合/内容/大小。
只输出 JSON: {{"name":"...","room_type":"...","summary":"..."}}"""


def _b64(img: np.ndarray, q: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode()


class QwenVL:
    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model

    def chat(self, images: list[np.ndarray], text: str, schema: dict, timeout=120) -> dict:
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(im)}"}}
                   for im in images]
        content.append({"type": "text", "text": text})
        body = json.dumps({
            "model": self.model, "temperature": 0.0, "max_tokens": 3072,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}},
            "messages": [{"role": "user", "content": content}]}).encode()
        # 绕过 shell 代理 (内网直连)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as r:
            resp = json.loads(r.read())
        return json.loads(resp["choices"][0]["message"]["content"])


class RegionGrowingEngine:
    def __init__(self, dataset, instances: list[dict], cfg: dict, img_long: int = 1024):
        self.ds = dataset
        self.insts = instances
        self.vl = QwenVL(cfg["vlm"]["base_url"], cfg["vlm"]["model"])
        self.img_long = img_long
        self.regions: dict[int, dict] = {}
        self.edges: list[dict] = []
        self.frames: dict[int, dict] = {}     # kf_idx -> {stamp, xy, rid, desc}
        self.votes: dict[tuple, Counter] = {}
        self._next = 1
        self.cur = -1
        self._last_judge_xy = None
        self._name_threads: list[threading.Thread] = []

    # ---------- 输入构造 ----------
    def _read(self, stamp: int) -> np.ndarray:
        img = cv2.imread(str(self.ds.bag / f"all_images/front_1/{stamp}.jpg"))
        h, w = img.shape[:2]
        s = self.img_long / max(h, w)
        return cv2.resize(img, (round(w * s), round(h * s)))

    def _cur_ctx(self) -> str:
        if self.cur < 0 or self.cur not in self.regions:
            return "(无, 这是建图起点第一帧, 请把当前所见作为第一个区域)"
        r = self.regions[self.cur]
        return (f"R{self.cur}: {r['summary']} (形状:{r['shape']}, 类型:{r['kind']}); "
                f"你上次在其中的位置: {r['last_pos']}")

    def _hist_ctx(self, cam_xy: np.ndarray) -> str:
        items = []
        for rid, r in self.regions.items():
            if rid == self.cur or not r["cells"]:
                continue
            cells = np.array(list(r["cells"]))
            d = np.linalg.norm(cells * VOTE_VOXEL - cam_xy, axis=1).min()
            if d < 12:
                items.append((d, rid, r["name"] or r["summary"]))
        items.sort()
        if not items:
            return "(暂无)"
        return "\n".join(f"- R{rid}: {name} (距当前约{d:.0f}米)" for d, rid, name in items[:6])

    # ---------- 判定 ----------
    def _judge(self, img: np.ndarray, cam_xy: np.ndarray) -> dict:
        text = JUDGE_PROMPT.format(cur_ctx=self._cur_ctx(), hist_ctx=self._hist_ctx(cam_xy))
        try:
            return self.vl.chat([img], text, JUDGE_SCHEMA)
        except Exception as e:
            print(f"  [judge 失败 {e}] 默认 same_space")
            return {"same_space": True, "returned_region": -1, "space_kind": "",
                    "shape": "", "space_summary": "", "my_position": "", "exit_reason": ""}

    # ---------- 区域生命周期 ----------
    def _new_region(self, out: dict) -> int:
        rid = self._next
        self._next += 1
        self.regions[rid] = {
            "id": rid, "kind": out["space_kind"], "shape": out["shape"],
            "summary": out["space_summary"], "last_pos": out["my_position"],
            "kinds": Counter([out["space_kind"]]), "frames": [], "cells": set(),
            "name": "", "type_zh": "", "name_summary": "", "named": False}
        return rid

    def _grow(self, rid: int, out: dict):
        r = self.regions[rid]
        if out["space_summary"]:
            r["summary"] = out["space_summary"]
        if out["my_position"]:
            r["last_pos"] = out["my_position"]
        if out["space_kind"]:
            r["kinds"][out["space_kind"]] += 1
            r["kind"] = r["kinds"].most_common(1)[0][0]

    def _coarse(self, kind: str) -> str:
        return "corridor" if any(k in kind for k in CORRIDOR_KW) else "room"

    def _footprint(self, cam_xy: np.ndarray) -> set:
        """相机圆盘 + 附近实例质心 → cell 集合."""
        cells = set()
        r = int(CAM_DISK_R / VOTE_VOXEL)
        cx, cy = (cam_xy / VOTE_VOXEL).astype(int)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    cells.add((cx + dx, cy + dy))
        for inst in self.insts:
            c = inst["centroid"]
            if np.hypot(c[0] - cam_xy[0], c[1] - cam_xy[1]) < 4.0:
                cells.add((int(c[0] / VOTE_VOXEL), int(c[1] / VOTE_VOXEL)))
        return cells

    def process(self, kf: int, stamp: int, cam_xy: np.ndarray):
        # 空间抽稀
        if (self._last_judge_xy is not None and self.cur >= 0
                and np.linalg.norm(cam_xy - self._last_judge_xy) < JUDGE_THIN):
            self._commit(kf, stamp, cam_xy, self.cur, self.regions[self.cur]["summary"])
            return
        self._last_judge_xy = cam_xy.copy()
        img = self._read(stamp)
        out = self._judge(img, cam_xy)

        if self.cur < 0:                              # 起点
            rid = self._new_region(out)
            self.cur = rid
        elif out["same_space"]:                       # 生长
            self._grow(self.cur, out)
            rid = self.cur
        else:                                          # 切换
            prev = self.cur
            self._close_region(prev)
            ret = out["returned_region"]
            target = None
            if ret in self.regions and ret != prev:   # 回访几何确认
                cells = np.array(list(self.regions[ret]["cells"]))
                if len(cells) and np.linalg.norm(cells * VOTE_VOXEL - cam_xy, axis=1).min() < RETURN_CONFIRM_M:
                    target = ret
            rid = target if target is not None else self._new_region(out)
            self.cur = rid
            self.edges.append({"a": prev, "b": rid, "via_kf": kf, "via_stamp": stamp,
                               "via_xy": [float(cam_xy[0]), float(cam_xy[1])],
                               "reason": out["exit_reason"]})
        self._commit(kf, stamp, cam_xy, rid, out.get("space_summary", ""))

    def _commit(self, kf, stamp, cam_xy, rid, desc):
        r = self.regions[rid]
        r["frames"].append(kf)
        foot = self._footprint(cam_xy)
        r["cells"].update(foot)
        for c in foot:
            self.votes.setdefault(c, Counter())[rid] += 1
        self.frames[kf] = {"stamp": stamp, "xy": [float(cam_xy[0]), float(cam_xy[1])],
                           "rid": rid, "desc": desc}

    # ---------- 命名 (延后到 finalize_regions, 建图后统一命名) ----------
    def _close_region(self, rid: int):
        pass   # 区域切换不立即命名; 命名在 finalize_regions (此时有最终实例做 objects/signage)

    def _name_region(self, rid: int):
        r = self.regions[rid]
        frames = r["frames"]
        summ = [self.frames[k]["desc"] for k in frames if self.frames[k]["desc"]]
        summ = list(dict.fromkeys(summ))[:6]
        objs = Counter(self._inst_label(i) for i in self._region_insts(rid))
        obj_str = ", ".join(f"{k}×{v}" for k, v in objs.most_common(8)) or "无"
        sign = ", ".join(self._region_signs(rid)) or "无"
        # 代表帧图 (帧序 1/3, 2/3)
        imgs = []
        for frac in (0.33, 0.66):
            k = frames[int(len(frames) * frac)]
            imgs.append(self._read(self.frames[k]["stamp"]))
        text = NAME_PROMPT.format(summaries="\n".join(f"- {s}" for s in summ),
                                  objects=obj_str, signage=sign, n_img=len(imgs))
        try:
            out = self.vl.chat(imgs, text, NAME_SCHEMA)
            r["name"], r["type_zh"], r["name_summary"] = out["name"], out["room_type"], out["summary"]
            print(f"  R{rid} → 「{out['name']}」({out['room_type']})")
        except Exception as e:
            print(f"  R{rid} 命名失败: {e}")

    # ---------- 实例/标牌归属 ----------
    def _inst_label(self, inst: dict) -> str:
        return inst.get("text") or inst["label"]

    def _region_of_xy(self, xy) -> int:
        """实例归属: 落在哪个区域 cells 内; 否则最近区域(<2m)."""
        c = (int(xy[0] / VOTE_VOXEL), int(xy[1] / VOTE_VOXEL))
        best, bd = -1, (2.0 / VOTE_VOXEL) ** 2
        for rid, r in self.regions.items():
            if c in r["cells"]:
                return rid
            for cell in r["cells"]:
                d = (cell[0] - c[0]) ** 2 + (cell[1] - c[1]) ** 2
                if d < bd:
                    bd, best = d, rid
        return best

    def _region_insts(self, rid: int) -> list[dict]:
        return [i for i in self.insts if i.get("_rid") == rid]

    def _region_signs(self, rid: int) -> list[str]:
        return [i["text"] for i in self.insts if i.get("_rid") == rid and i.get("label") == "sign"]

    # ---------- 主流程 ----------
    def run(self, stamps: list[int], poses_xy: list, log_every: int = 30):
        n = len(stamps)
        for kf in range(n):
            self.process(kf, stamps[kf], np.asarray(poses_xy[kf]))
            if (kf + 1) % log_every == 0:
                print(f"  [{kf+1}/{n}] 区域数={len(self.regions)} 当前R{self.cur} "
                      f"«{self.regions[self.cur]['kind']}»", flush=True)
        self.finalize_regions(self.insts)

    def finalize_regions(self, insts):
        """建图后统一: 实例归属 + 碎片/合并 + 命名所有区域 (用最终实例做 objects/signage)."""
        self.insts = insts
        for inst in insts:
            inst["_rid"] = self._region_of_xy(inst["centroid"][:2])
        self._absorb_fragments()          # 帧数<3 碎片并入时序前驱
        self._merge_small_corridors()     # 小走廊段并入相邻大走廊
        for inst in insts:                # 用合并后 cells 重新归属
            inst["_rid"] = self._region_of_xy(inst["centroid"][:2])
        for rid in list(self.regions):    # 命名所有区域 (异步并行)
            r = self.regions[rid]
            if not r["named"] and len(r["frames"]) >= 2:
                r["named"] = True
                t = threading.Thread(target=self._name_region, args=(rid,), daemon=True)
                t.start()
                self._name_threads.append(t)
        for t in self._name_threads:
            t.join(timeout=120)

    def _cells_adjacent(self, ca: set, cb: set, thr: float = 0.55) -> bool:
        rr = int(thr / VOTE_VOXEL) + 1
        for (x, y) in ca:
            for dx in range(-rr, rr + 1):
                for dy in range(-rr, rr + 1):
                    if (x + dx, y + dy) in cb:
                        return True
        return False

    def _merge_small_corridors(self, small: int = 55):
        """小走廊碎片(cells<small)并入相邻的大走廊, 不动房间, 不并大走廊之间."""
        changed = True
        while changed:
            changed = False
            for rid in list(self.regions):
                r = self.regions.get(rid)
                if not r or len(r["cells"]) >= small or self._coarse(r["kind"]) != "corridor":
                    continue
                cand = [(len(o["cells"]), oid) for oid, o in self.regions.items()
                        if oid != rid and self._coarse(o["kind"]) == "corridor"
                        and len(o["cells"]) >= small and self._cells_adjacent(r["cells"], o["cells"])]
                if not cand:
                    continue
                best = max(cand)[1]
                o = self.regions[best]
                o["cells"].update(r["cells"])
                o["frames"].extend(r["frames"])
                for inst in self.insts:
                    if inst.get("_rid") == rid:
                        inst["_rid"] = best
                for e in self.edges:
                    if e["a"] == rid: e["a"] = best
                    if e["b"] == rid: e["b"] = best
                del self.regions[rid]
                changed = True
                break
        self.edges = [e for e in self.edges if e["a"] != e["b"]]

    def _absorb_fragments(self):
        for rid in list(self.regions):
            r = self.regions.get(rid)
            if r and len(r["frames"]) < 3 and len(self.regions) > 1:
                pred = next((e["a"] for e in self.edges if e["b"] == rid and e["a"] in self.regions), None)
                if pred is not None and pred != rid:
                    self.regions[pred]["cells"].update(r["cells"])
                    self.regions[pred]["frames"].extend(r["frames"])
                    for inst in self.insts:
                        if inst.get("_rid") == rid:
                            inst["_rid"] = pred
                    for e in self.edges:            # 重定向边而非丢弃 (保住连接关系)
                        if e["a"] == rid:
                            e["a"] = pred
                        if e["b"] == rid:
                            e["b"] = pred
                    del self.regions[rid]
        self.edges = [e for e in self.edges if e["a"] != e["b"]]   # 去自环

    # ---------- 导出 ----------
    def export(self) -> dict:
        from .viz_rerun import _PALETTE
        # 用合并后的 region cells 直接导出 (votes 的 rid 合并后已过时)
        region_cells = {rid: [[cx * VOTE_VOXEL, cy * VOTE_VOXEL] for cx, cy in r["cells"]]
                        for rid, r in self.regions.items()}
        out_regions = []
        for i, (rid, r) in enumerate(sorted(self.regions.items())):
            cells = region_cells.get(rid, [])
            if len(cells) < 6:
                continue
            insts = self._region_insts(rid)
            arr = np.array(cells)
            bbox = [arr.min(0).tolist(), arr.max(0).tolist()]
            size = [round(bbox[1][0] - bbox[0][0], 1), round(bbox[1][1] - bbox[0][1], 1)]
            col = _PALETTE[i % len(_PALETTE)].tolist()
            # 实例在区域内的方位描述
            members = []
            cen = arr.mean(0)
            for inst in insts:
                members.append({"id": inst["id"], "label": self._inst_label(inst),
                                "pos_in_region": self._bearing(inst["centroid"][:2], cen, size)})
            out_regions.append({
                "id": rid, "name": r["name"] or r["kind"] or f"区域{rid}",
                "kind": r["kind"], "type_zh": r["type_zh"], "shape": r["shape"],
                "summary": r["name_summary"] or r["summary"],
                "color": col, "cells": cells, "bbox": bbox,
                "size_m": size, "area_m2": round(len(cells) * VOTE_VOXEL ** 2, 1),
                "n_frames": len(r["frames"]), "members": members})
        # 连接实例: 每条边找 via 点最近的 door/elevator/门类实例
        conns = []
        for e in self.edges:
            if e["a"] not in self.regions or e["b"] not in self.regions or e["a"] == e["b"]:
                continue
            via = np.array(e["via_xy"])
            door = self._nearest_portal(via)
            conns.append({"a": e["a"], "b": e["b"], "via_xy": e["via_xy"],
                          "reason": e["reason"],
                          "portal_inst": door["id"] if door else None,
                          "portal_label": (door.get("text") or door["label"]) if door else "门/通道",
                          "portal_xy": door["centroid"][:2] if door else e["via_xy"]})
        return {"regions": out_regions, "connections": conns,
                "inst_region": {i["id"]: i.get("_rid", -1) for i in self.insts}}

    def _bearing(self, xy, center, size) -> str:
        dx, dy = xy[0] - center[0], xy[1] - center[1]
        if abs(dx) < size[0] * 0.2 and abs(dy) < size[1] * 0.2:
            return "中央"
        ew = "东" if dx > 0 else "西"
        ns = "北" if dy > 0 else "南"
        parts = []
        if abs(dy) > size[1] * 0.2:
            parts.append(ns)
        if abs(dx) > size[0] * 0.2:
            parts.append(ew)
        return "".join(parts) + "侧"

    def _nearest_portal(self, xy: np.ndarray):
        best, bd = None, 3.0
        for inst in self.insts:
            if inst["label"] not in ("door", "elevator", "elevator door"):
                continue
            d = np.hypot(inst["centroid"][0] - xy[0], inst["centroid"][1] - xy[1])
            if d < bd:
                bd, best = d, inst
        return best

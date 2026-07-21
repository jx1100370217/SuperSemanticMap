"""文字标牌挖掘: OCR 门牌/公司名 → 3D 反投影 → 跨帧聚类 → sign 实例.

论文局限(VII)承认依赖预定义 prompt 列表, 无法识别开放世界文字实体。
本模块补齐该能力: 用 OCR 从 front_1 4K 原图读取墙面/门上的公司名与门牌号,
反投影为带文字语义的 3D "sign" 实例, 支持 "带我去晟和新能源公司" 式语义导航。

- OCR: RapidOCR (PP-OCRv4 中英文, 离线)
- 反投影: OCR box 中心(4K 坐标)→ 缩放到建图分辨率 → MoGe 深度缓存 → world
- 过滤: 玻璃反光倒影(高度<地面)、竖排春联装饰(高瘦框)、低置信
- 聚类: 文字相似 + 3D 邻近 → 同一标牌 (多帧观测取中位, 抗单帧噪声)
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import cv2
import numpy as np

CAM_HEIGHT = 1.15          # 相机距地面高度 (与 nav_export 一致)
# 标牌相对地面高度带: 门/墙上的目的地标牌一般 <2.3m; 吊顶下的方向指示牌(安全出口/
# ←洗手间 之类) 挂 2.3m 以上, 位置指路而非设施本身, 排除之避免误当导航目的地
SIGN_H_MIN, SIGN_H_MAX = 0.35, 2.25
MIN_CONF = 0.6
MIN_CHARS = 2
VERT_ASPECT = 1.7          # box 高/宽 > 此值视为竖排(春联装饰), 丢弃
CLUSTER_DIST = 1.4         # 初聚: 同标牌 3D 聚类半径 (m)
MERGE_DIST = 4.0           # 后合并: 同文字标牌合并半径 (玻璃门 logo 深度跳变可达 3m)
SIGN_ID_BASE = 10000       # sign 实例 id 从此起, 避开几何实例


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


# 贴门/柱上的设施门牌 (位置=设施本身, 降 OCR 门槛保留). 洗手间门口标识牌属此类
# (离地~1.85m, 由 SIGN_H_MAX=2.25 保留); 走廊吊顶的方向指示牌(>2.25m)仍被高度过滤
DOOR_FACILITY_KW = ("强电井", "弱电井", "会议室", "前台", "茶水间", "机房", "配电",
                    "消防", "洗手间", "卫生间", "厕", "盥洗", "母婴")


def is_numeric_code(s: str) -> bool:
    """门牌号/楼层号类短码 (纯数字或字母数字, 无中文): 需精确匹配, 不做模糊."""
    s = s.replace(" ", "")
    return (2 <= len(s) <= 6 and any(c.isdigit() for c in s)
            and all(c.isalnum() and not ("一" <= c <= "鿿") for c in s))


def text_similar(a: str, b: str) -> bool:
    """中英混合的宽松相似; 门牌号类要求精确 (避免 2802/2805 误合并)."""
    a2, b2 = a.replace(" ", ""), b.replace(" ", "")
    if not a2 or not b2:
        return False
    if is_numeric_code(a2) or is_numeric_code(b2):
        return a2 == b2
    if a2 in b2 or b2 in a2:
        return True
    short, long = (a2, b2) if len(a2) <= len(b2) else (b2, a2)
    common = sum(1 for c in set(short) if c in long)
    return common / len(set(short)) > 0.6


@dataclass
class SignObs:
    text: str
    conf: float
    xyz: np.ndarray
    t: float
    stamp: int
    box: tuple = None   # OCR 4K 像素 (x0,y0,x1,y1), 供反查观测图


@dataclass
class Sign:
    obs: list[SignObs] = field(default_factory=list)

    def add(self, o: SignObs):
        self.obs.append(o)

    @property
    def centroid(self) -> np.ndarray:
        return np.median(np.stack([o.xyz for o in self.obs]), axis=0)

    @property
    def text(self) -> str:
        # 取最高置信观测里最长的文字 (最完整)
        best = max(self.obs, key=lambda o: (o.conf, len(o.text)))
        # 若存在更长且相似的文字, 用更长的
        cand = [o.text for o in self.obs if text_similar(o.text, best.text)]
        return max(cand, key=len)

    @property
    def conf(self) -> float:
        return max(o.conf for o in self.obs)


class SignMiner:
    def __init__(self, dataset, use_gpu: bool = False):
        from rapidocr_onnxruntime import RapidOCR
        self.ds = dataset
        self.ocr = RapidOCR()
        # 4K 原图目录
        self.raw_dir = dataset.bag / "all_images/front_1"

    def _raw_path(self, stamp: int):
        return self.raw_dir / f"{stamp}.jpg"

    def _depth_at(self, fr, u1280: float, v1280: float) -> float | None:
        """建图分辨率下 (u,v) 邻域稳健深度中位."""
        H, W = fr.depth.shape
        u, v = int(round(u1280)), int(round(v1280))
        if not (0 <= u < W and 0 <= v < H):
            return None
        r = 4
        u0, u1 = max(0, u - r), min(W, u + r + 1)
        v0, v1 = max(0, v - r), min(H, v + r + 1)
        patch = fr.depth[v0:v1, u0:u1]
        vmask = fr.valid[v0:v1, u0:u1] & (patch > 0.25) & (patch < 15)
        if vmask.sum() < 3:
            return None
        return float(np.median(patch[vmask]))

    def mine(self, sample_every: int = 6, log_every: int = 20) -> list[dict]:
        """遍历建图帧的子采样, OCR + 反投影, 返回 sign 实例 dict 列表."""
        stamps = self.ds.stamps
        obs_all: list[SignObs] = []
        n_ocr = 0
        for i in range(0, len(stamps), sample_every):
            stamp = stamps[i]
            raw = cv2.imread(str(self._raw_path(stamp)))
            if raw is None:
                continue
            H4k, W4k = raw.shape[:2]
            result, _ = self.ocr(raw)
            n_ocr += 1
            if not result:
                continue
            fr = self.ds.frame(i)   # 深度缓存命中
            H1280, W1280 = fr.depth.shape
            sx, sy = W1280 / W4k, H1280 / H4k
            cam = fr.T_WC[:3, 3]
            ground_z = cam[2] - CAM_HEIGHT
            for box, text, conf in result:
                text = normalize_text(text)
                # 门牌类设施(会议室/强电井, 贴门上)降门槛; 方向指示牌(洗手间/安全出口/
                # 电梯, 多为吊顶高处)不降高度, 由 SIGN_H_MAX 统一排除吊挂牌
                min_conf = 0.5 if any(k in text for k in DOOR_FACILITY_KW) else MIN_CONF
                if conf < min_conf or len(text.replace(" ", "")) < MIN_CHARS:
                    continue
                xs = [p[0] for p in box]; ys = [p[1] for p in box]
                w = max(xs) - min(xs); h = max(ys) - min(ys)
                if h > VERT_ASPECT * max(w, 1):   # 竖排春联装饰
                    continue
                cx4k, cy4k = float(np.mean(xs)), float(np.mean(ys))
                d = self._depth_at(fr, cx4k * sx, cy4k * sy)
                if d is None:
                    continue
                # 反投影到相机系 → world (用 1280 内参)
                u1280, v1280 = cx4k * sx, cy4k * sy
                xc = (u1280 + 0.5 - fr.K[0, 2]) * d / fr.K[0, 0]
                yc = (v1280 + 0.5 - fr.K[1, 2]) * d / fr.K[1, 1]
                pc = np.array([xc, yc, d])
                pw = fr.T_WC[:3, :3] @ pc + cam
                rel_h = pw[2] - ground_z
                if not (SIGN_H_MIN <= rel_h <= SIGN_H_MAX):  # 倒影/天花板/吊挂方向牌过滤
                    continue
                obs_all.append(SignObs(text, float(conf), pw, fr.t_sec, stamp,
                                       box=(min(xs), min(ys), max(xs), max(ys))))
            if n_ocr % log_every == 0:
                print(f"  OCR {n_ocr} frames, {len(obs_all)} text obs", flush=True)

        signs = self._cluster(obs_all)
        print(f"文字标牌挖掘: {n_ocr} 帧 OCR → {len(obs_all)} 观测 → {len(signs)} 个标牌")
        return self._to_dicts(signs)

    def _cluster(self, obs: list[SignObs]) -> list[Sign]:
        """两阶段: 初聚(文字相似+近邻) → 后合并(同文字大半径, 抗玻璃深度跳变)."""
        signs: list[Sign] = []
        for o in sorted(obs, key=lambda x: -x.conf):
            hit = None
            for s in signs:
                if (np.linalg.norm(s.centroid - o.xyz) < CLUSTER_DIST
                        and any(text_similar(o.text, x.text) for x in s.obs)):
                    hit = s
                    break
            if hit is None:
                hit = Sign()
                signs.append(hit)
            hit.add(o)
        # 后合并: 文字相似且质心 < MERGE_DIST 的簇并为一个 (同名门牌深度散开)
        merged = True
        while merged:
            merged = False
            for i in range(len(signs)):
                for j in range(i + 1, len(signs)):
                    if (np.linalg.norm(signs[i].centroid - signs[j].centroid) < MERGE_DIST
                            and text_similar(signs[i].text, signs[j].text)):
                        signs[i].obs.extend(signs[j].obs)
                        signs.pop(j)
                        merged = True
                        break
                if merged:
                    break
        signs = [s for s in signs if len(s.obs) >= 2]
        # 全局同名去重: 文字相似但异处的少观测簇 = 玻璃反射鬼影/OCR 错字, 丢弃
        # (翰德 34obs 保留, 榆德 3obs 反射鬼影丢弃; 门牌号因 is_numeric_code 精确不误伤)
        signs.sort(key=lambda s: -len(s.obs))
        kept: list[Sign] = []
        for s in signs:
            # 文字相似但观测数远少于同名主簇 = 玻璃反射/OCR错字鬼影 (纯比例, 不设绝对上限,
            # 否则反射帧多时绕过; 门牌号因 is_numeric_code 精确匹配不误伤 2802/2805)
            ghost = any(text_similar(s.text, k.text) and len(s.obs) <= 0.3 * len(k.obs)
                        for k in kept)
            if not ghost:
                kept.append(s)
        return kept

    @staticmethod
    def to_graph_lines(signs: list[dict]) -> str:
        return signs_to_graph_lines(signs)

    @staticmethod
    def _is_quality(text: str, conf: float, n_obs: int) -> bool:
        """收紧过滤: 清 OCR 乱码/碎片, 保留有意义的公司名/门牌/设施."""
        if conf < 0.88 or n_obs < 3:
            return False
        t = text.replace(" ", "")
        if t and all(c.isascii() and c.isdigit() for c in t):  # 纯数字须完整门牌号
            return len(t) >= 3 and set(t) != {"0"}
        return True

    def _to_dicts(self, signs: list[Sign]) -> list[dict]:
        signs = [s for s in signs if self._is_quality(s.text, s.conf, len(s.obs))]
        out = []
        for k, s in enumerate(sorted(signs, key=lambda x: -len(x.obs))):
            cen = s.centroid
            ts = sorted(o.t for o in s.obs)
            best = max(s.obs, key=lambda o: o.conf)   # 最高置信观测 → 反查观测图
            out.append({
                "id": SIGN_ID_BASE + k,
                "label": "sign",
                "text": s.text,
                "name": f"sign_{SIGN_ID_BASE + k}",
                "centroid": [round(float(v), 3) for v in cen],
                "status": "active",
                "first_t": round(ts[0], 1), "last_t": round(ts[-1], 1),
                "conf": round(s.conf, 3), "n_obs": len(s.obs),
                "best_stamp": int(best.stamp),
                "best_box": [float(b) for b in best.box] if best.box else None,
                "bbox": [[round(float(cen[0] - 0.15), 3), round(float(cen[1] - 0.15), 3), round(float(cen[2] - 0.12), 3)],
                         [round(float(cen[0] + 0.15), 3), round(float(cen[1] + 0.15), 3), round(float(cen[2] + 0.12), 3)]],
                "events": [[round(ts[0], 1), "appeared"]],
                "traj": [],
                "n_pts": 0,
            })
        return out


def signs_to_graph_lines(signs: list[dict]) -> str:
    """把文字标牌序列化为 VLM 可读的 SIGN 节点 (带识别文字)."""
    lines = ["# TEXT SIGNS (OCR-mined door/company nameplates; the robot can navigate to these).",
             "# SIGN <sign_id> text=\"<recognized text>\" center=(x,y,z)"]
    for s in signs:
        c = s["centroid"]
        lines.append(f'SIGN {s["name"]} text="{s["text"]}" '
                     f'center=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f}) confidence={s["conf"]:.2f}')
    return "\n".join(lines)

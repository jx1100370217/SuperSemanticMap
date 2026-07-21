"""对 signs.json 做最终清理: 全局同名去重(反射鬼影) + 注入 config.known_signs.
可在挖掘后快速运行, 不需重挖 (去重逻辑与 text_signs 一致, 这里作用于已聚类结果)."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supersemanticmap.text_signs import (DOOR_FACILITY_KW, SIGN_ID_BASE, is_numeric_code, text_similar)
from supersemanticmap.vlm_region import QwenVL

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(ROOT / "config/supersemanticmap.yaml"))

DEST_SCHEMA = {"type": "object", "properties": {
    "keep": {"type": "array", "items": {"type": "integer"}}}, "required": ["keep"]}
DEST_PROMPT = (
    "以下是从一栋写字楼里 OCR 识别到的文字(每行 '编号: 文字')。判断每条是不是楼里"
    "**某个公司/机构/房间的名牌或招牌**(可作为导航目的地):\n"
    "- 保留: 任何公司/机构/团队的名称——中文或英文都算,包括科技公司的英文名与带 .Ai/.com "
    "的名字(如 DEEPROUTE.Ai、AGILE·X、PHYMI 这类都是入驻公司,保留);门牌号/房间号;"
    "房间或设施名(会议室/洗手间/强弱电井/前台/机房等)。\n"
    "- 剔除: 消费品牌(饮料/显示器/服装等实物商品上的牌子,如 农夫山泉、ViewSonic);"
    "广告标语与宣传海报;证书/资质/日期文字;装饰性文字。\n"
    "- 也剔除: 不是完整可辨认名称的字母串或残字——OCR 乱码、拼写残缺、只截到半个词"
    "(例如只有几个孤立字母、明显读不通的组合),这类无法作为目的地。\n"
    "判断关键: 这块牌子是不是贴在办公室门口/墙上、代表某个组织或房间, 且文字完整可辨认? "
    "是则保留。\n"
    "只返回要保留的编号 JSON: {\"keep\": [编号,...]}。\n\n")


def filter_destinations(signs):
    """用 Qwen3.5-35B 语义分类, 只留可导航目的地(公司名/门牌/设施), 剔除广告/海报/碎片.
    门牌号与设施词无条件保留(最明确的目的地); VLM 失败则保留全部(不误删)."""
    if not signs:
        return signs
    listing = "\n".join(f"{i}: {s['text']}" for i, s in enumerate(signs))
    try:
        r = QwenVL(cfg["vlm"]["base_url"], cfg["vlm"]["model"]).chat([], DEST_PROMPT + listing, DEST_SCHEMA, timeout=90)
        keep_idx = set(r.get("keep", []))
    except Exception as e:
        print(f"  目的地过滤 VLM 失败, 保留全部: {e}")
        return signs
    out, drop = [], []
    for i, s in enumerate(signs):
        force = is_numeric_code(s["text"]) or any(k in s["text"] for k in DOOR_FACILITY_KW)
        (out if (i in keep_idx or force) else drop).append(s)
    for s in drop:
        print(f'  剔除非目的地: "{s["text"]}"')
    print(f'  语义目的地过滤: {len(signs)} → {len(out)}')
    return out
sf = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/navmap/signs.json"
signs = json.loads(sf.read_text())

# 全局同名去重: 观测远少于同名主簇的判为反射/错字鬼影
signs.sort(key=lambda s: -s["n_obs"])
kept = []
for s in signs:
    if any(text_similar(s["text"], k["text"]) and s["n_obs"] <= 0.3 * k["n_obs"] for k in kept):
        print(f'  去重反射鬼影: "{s["text"]}" {s["n_obs"]}obs @{s["centroid"][:2]}')
        continue
    kept.append(s)


def is_quality(s):
    """收紧过滤: 清 OCR 乱码/碎片, 保留有意义的公司名/门牌/设施."""
    if s["conf"] < 0.88 or s["n_obs"] < 3:
        return False
    t = s["text"].replace(" ", "")
    if t and all(c.isascii() and c.isdigit() for c in t):  # 纯数字: 须完整门牌号
        return len(t) >= 3 and set(t) != {"0"}
    return True


before = len(kept)
dropped = [s for s in kept if not is_quality(s)]
kept = [s for s in kept if is_quality(s)]
for s in dropped:
    print(f'  清噪声碎片: "{s["text"]}" {s["n_obs"]}obs conf{s["conf"]:.2f}')
print(f'  质量过滤: {before} → {len(kept)}')

# 语义目的地过滤: 剔除广告/海报/商品品牌/证书日期/OCR碎片, 只留可导航标牌
kept = filter_destinations(kept)

# 注入人工指认的关键设施
for ks in cfg.get("known_signs", []):
    x, y, z = ks["xyz"]
    if any(text_similar(ks["text"], k["text"])
           and np.linalg.norm(np.array(k["centroid"][:2]) - [x, y]) < 3.0 for k in kept):
        continue  # 已自动挖到附近的同名, 不重复注入
    kept.append({
        "id": SIGN_ID_BASE + 900 + len(kept), "label": "sign", "text": ks["text"],
        "name": f"sign_{SIGN_ID_BASE + 900 + len(kept)}",
        "centroid": [round(float(x), 3), round(float(y), 3), round(float(z), 3)],
        "status": "active", "first_t": 0.0, "last_t": 0.0, "conf": 0.98, "n_obs": 4,
        "bbox": [[x - 0.15, y - 0.15, z - 0.12], [x + 0.15, y + 0.15, z + 0.12]],
        "events": [[0.0, "appeared"]], "traj": [], "n_pts": 0,
        "source": ks.get("note", "known"),
    })
    print(f'  注入设施标牌: "{ks["text"]}" @({x},{y},{z})')

sf.write_text(json.dumps(kept, ensure_ascii=False, indent=1))
print(f"\n{len(signs)} → {len(kept)} 标牌 written to {sf}")

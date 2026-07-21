"""论文 IV-D: 4D 场景图 × VLM 的语言接地与路点生成.

- 输入: 自然语言指令 + 序列化场景图 (IV-D-a)
- VLM 在 <answer></answer> 内返回目标实例 ID (IV-D-b)
- 解析后取实例 3D 质心作为导航路点
论文用 Gemini 2.0 Flash; 此处用局域网 vLLM (Qwen3.5-35B-A3B, OpenAI 兼容).
"""
from __future__ import annotations

import json
import re
import urllib.request

SYSTEM_PROMPT = """You are the reasoning module of a mobile robot. You receive:
1. A serialized 4D scene graph of the environment built by the robot's SLAM system.
   NODE lines: object instances with unique id (label_id), 3D center (x,y,z) in meters
   (world frame, z-up), status (active = currently present; disappeared = was removed
   or moved away), first/last seen times in seconds.
   EDGE lines: current spatial relations (on / beside).
   EVENT lines: appearance/disappearance/reappearance history (temporal edges).
   SIGN lines: text nameplates read from the environment by OCR — company names,
   door/room numbers (e.g. text="翰德人力集团", text="晟和新能源", text="2807").
   Each SIGN has an id (sign_XXXXX) and a 3D center. When the user names a company,
   organization, shop, room number, or any written text (e.g. "带我去晟和新能源公司",
   "go to room 2807", "take me to Hande Human Resources"), match it against the SIGN
   text (allow partial / fuzzy match and Chinese/English equivalents) and return that
   SIGN's id as the target. The robot navigates to the sign's 3D location (the doorway).
2. A natural-language instruction from a human.

Reason over spatial relations (distances from 3D centers, on/beside edges) and temporal
history (events, first/last seen) to ground the instruction to target instance(s).
The instruction may be in any language (e.g. Chinese or English); RESPOND IN THE SAME
LANGUAGE as the instruction. Keep reasoning SHORT (2-4 sentences; compute only the few
most relevant distances, no exhaustive enumeration), then output the chosen instance
id(s) inside a single <answer></answer> tag (ids always keep their original English
form). For a single-goal instruction: <answer>chair_12</answer>. For sequential
instructions ("go to A, then B" / "先去A再去B"): ids in visiting order separated by
semicolons, e.g. <answer>table_40; sofa_3</answer>. If the instruction refers to a
past/removed object, you may select a disappeared instance (the robot will navigate
to its last known position)."""


class VLMGrounder:
    def __init__(self, cfg: dict):
        v = cfg["vlm"]
        self.url = v["base_url"].rstrip("/") + "/chat/completions"
        self.model = v["model"]
        self.temperature = float(v.get("temperature", 0.1))

    @staticmethod
    def _lang_hint(instruction: str) -> str:
        # 含 CJK 字符 → 要求中文推理 (ids 保持英文)
        if any("一" <= c <= "鿿" for c in instruction):
            return ("\n请用中文简要推理（2~4 句），实例 id 保持英文原样，"
                    "最后把目标 id 放进 <answer></answer>。")
        return ""

    def query(self, scene_graph_text: str, instruction: str,
              timeout: float = 120.0) -> dict:
        body = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": 8192,
            "chat_template_kwargs": {"enable_thinking": False},  # 防长思考吞 token
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": f"SCENE GRAPH:\n{scene_graph_text}\n\nINSTRUCTION: {instruction}"
                            + self._lang_hint(instruction)},
            ],
        }).encode()
        req = urllib.request.Request(self.url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read())
        text = resp["choices"][0]["message"]["content"]
        m = re.findall(r"<answer>\s*([A-Za-z0-9_;,\s]+?)\s*</answer>", text)
        ids: list[str] = []
        if m:
            for tok in re.split(r"[;,]", m[-1]):
                tok = tok.strip().replace(" ", "_")
                if re.fullmatch(r"[A-Za-z][A-Za-z_]*_\d+", tok):
                    ids.append(tok)
        return {"raw": text, "answer_id": ids[0] if ids else None, "answer_ids": ids}


def ground_instruction(graph, grounder: VLMGrounder, instruction: str,
                       robot_pos=None, t_now: float = 0.0):
    """指令 → (目标实例 id, 3D 路点, VLM 原文)."""
    sg = graph.serialize(robot_pos=robot_pos, t_now=t_now)
    out = grounder.query(sg, instruction)
    wp = graph.resolve_answer(out["answer_id"]) if out["answer_id"] else None
    return out["answer_id"], wp, out["raw"]

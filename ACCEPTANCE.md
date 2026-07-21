# SuperSemanticMap 复现验收指南

## 交互式导航页面（VLN, 论文 IV-D / V-G）

```bash
cd /home/jx/codes/SuperSemanticMap
/home/jx/miniconda3/envs/mast3r-slam/bin/python scripts/nav_server.py 9091
```

浏览器打开 **http://127.0.0.1:9091/**（页面标签需在前台，Chrome 会节流后台标签的动画）：
- 输入自然语言指令（**支持中文**，中文指令会得到中文推理）→ VLM 在序列化 4D 场景图上接地（右侧显示推理过程）
  → 目标实例序列 → 占据栅格 A* 规划 → 机器人沿路径动画执行，逐段"✓ 到达"
- 支持**多段顺序指令**（"Go to A, then go to B"）与**时序记忆导航**
  （"Take me to where the monitor that disappeared used to be" → 导航到已消失物体的最后位置）
- **文字标牌语义导航**（OCR 门牌/公司名，论文外增强）：说"带我去晟和新能源公司"、
  "带我去翰德人力集团"、"去 2807 房间"、"带我去女洗手间"，VLM 匹配 OCR 识别的门牌文字
  → 导航到该标牌位置。地图上金色🪧标记即文字标牌，点击可看识别文字/置信度；
  可用左侧"文字标牌(OCR)"开关。34 个标牌含公司名/门牌号(2802~2809)/女洗手间/会议室/强电井等。
  已修玻璃反射鬼影（"榆德人力集团"这类反射错字已去重，同名只保留正确的一个）。
  **电梯**是无文字金属门，由 GroundingDINO 的 elevator 类别作为几何实例检测（普通彩色框）。
  重新挖掘标牌：`python scripts/mine_signs.py`（复用深度缓存，不需重新建图）。
- 左下 BEV 占据栅格实时显示规划路径与机器人；左上图层开关；点击任意实例框可查看
  其时空信息（类别后验/出现区间/事件历史）并一键"导航到此实例"
- 依赖：navmap 数据（建图时自动导出到 outputs/navmap）+ L40 vLLM 服务

## 建图可视化页面（验收入口）

```bash
bash /home/jx/codes/SuperSemanticMap/scripts/serve_web.sh
```

然后浏览器打开（**确保浏览器窗口在前台，后台标签页会被 Chrome 节流不渲染**）：

> http://127.0.0.1:9090/?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9876%2Fproxy

页面内容（对应论文 Fig.2/Fig.3）：
- **左侧 4D Spatio-Temporal Map**：稠密背景点云（几何层）+ 彩色实例点云与 3D 框（实例层，标签如 `chair_39`）+ 场景图空间边（橙=on，绿=beside，拓扑层）+ 机器人轨迹（青色）+ 实例质心轨迹（时间边）
- **右上 2D Detections**：front_1 当前帧 + GroundingDINO+SAM2 检测框（含实例 ID）
- **右下 Change Events**：appeared / disappeared / reappeared 事件流（时空变化检测）
- **底部时间轴**：拖动回放全程 361s；消失的实例变为灰色幽灵点云（4D 记忆）

## 语言查询（论文 IV-D VLN 接口）

```bash
cd /home/jx/codes/SuperSemanticMap
# 空间关系接地（自动返回目标实例与 3D 路点）
/home/jx/miniconda3/envs/mast3r-slam/bin/python scripts/query_vlm.py \
    "I need to put a document on the table near the refrigerator. Which table?"
# 时序记忆查询
/home/jx/miniconda3/envs/mast3r-slam/bin/python scripts/query_vlm.py \
    "Which monitor disappeared during the run and where was it last seen?"
```

依赖 L40 vLLM 服务（Qwen3.5-35B-A3B @ 192.168.50.72:8299）。若服务未起：
```bash
ssh L40
conda activate qwen3
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/qwen3/lib:$LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=1 nohup vllm serve /home/ubuntu/Disk/models/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --served-model-name Qwen3.5-35B-A3B --port 8299 --max-model-len 32768 \
  --gpu-memory-utilization 0.85 > /tmp/vllm_sm.log 2>&1 &
```

## 重新建图

```bash
cd /home/jx/codes/SuperSemanticMap
HF_HUB_OFFLINE=1 /home/jx/miniconda3/envs/mast3r-slam/bin/python scripts/run_mapping.py
```
全量 1147 建图帧约 4 分钟（深度有缓存时），首跑约 6 分钟。产物在 `outputs/`：
`supersemanticmap.rrd`（可视化）、`scene_graph.txt`（序列化 4D 场景图）、`change_log.txt`（变化事件）。

## 关键运行指标（本机 RTX 5090）

| 模块 | 论文 (4090 Laptop) | 本复现 (5090) |
|---|---|---|
| 全管线 | 实时 | 1.6×实时（4.9-6.1 fps vs 数据 3.2Hz） |
| 深度(MoGe-2 替代 LiDAR) | — | 86ms/帧 |
| 2D 检测+分割 | 1 Hz | 1.6 Hz（129ms/次） |
| 几何一致性+建图 | 3 Hz | 3.2 Hz（53ms/帧） |
| 场景图 | 5 Hz | 每建图帧（32ms） |

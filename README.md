# SuperSemanticMap

**实时开放词表时空语义 SLAM + 视觉语言导航平台**

SuperSemanticMap 在**单目相机 + VIO** 的数据流上增量构建带语义的 **4D 场景图**——
每个物体实例都带有几何、开放词表语义、空间关系与随时间的出现/消失事件——并在其上
支持**自然语言导航**("带我去晟和新能源公司")。配套一个**建图 / 导航 / 管理**
三合一的浏览器交互平台，全流程可视化、可交互、可增量。

- **输入**: YR-ROBOT insight9 数据包(front_1 4K 单目 6.35Hz + `/insight/vio_100hz` VIO；办公室 361s，~30m×24m)
- **无需 LiDAR / 深度传感器 / 标定文件** —— 深度、内参、外参全部从单目 + IMU 自恢复

---

## ✨ 特性

**时空语义 SLAM**
- **开放词表实例地图**: GroundingDINO + SAM2 检测分割，跨帧关联为持久 3D 实例
- **运动补偿跟踪**: 3D→2D 投影先验 + ByteTrack 式两阶段关联，抗漏检/遮挡
- **概率几何一致性**: log-odds 占据 + 三态逆传感器模型(可见/遮挡/消失)，正确处理物体移走/出现
- **贝叶斯语义融合**: 多帧类别后验，抗单帧误检
- **4D 场景图**: 空间关系(On/Beside) + 时间事件(轨迹/出现/消失) + 文本序列化 → VLM 接地

**平台能力**
- **四功能在线同步**: 建图的同时，**语义区域生长 / OCR 文字标牌 / 实例空间描述** 三者并行推进
- **开放世界文字标牌导航**: OCR 公司名/门牌 → 3D 反投影 → **观测图反查** + **VLM 语义目的地过滤**
- **语义区域生长**: VLM 逐帧判定空间连续性 → 房间/走廊区域 + 出入口连接实例
- **自然语言导航**: VLM 场景图接地 → BEV 可通行栅格 A\* → 分段路径跟随(**走过即抹除、当前段发光**)
- **三 Tab 交互平台**: 增量建图(实时进度 · **可优雅停止** · **多地图管理**) / 可视化导航 / 节点区域管理

---

## 🏗 建图管线

```mermaid
flowchart LR
  A["front_1 4K + VIO"] --> B["MoGe-2<br/>度量单目深度"]
  A --> C["GroundingDINO + SAM2<br/>开放词表检测分割"]
  C --> D["运动补偿<br/>Kalman 跟踪"]
  B --> E
  D --> E["实例 3D 地图<br/>几何一致性 + 语义融合"]
  E --> F["4D 场景图<br/>空间边 + 时间边"]
  F --> G["VLM 接地 → A star → 路径跟随"]
  E -.在线并行.-> H["区域生长 · OCR 标牌 · 实例描述"]
```

---

## 🚀 快速开始

### 环境

conda `mast3r-slam`(torch2.8 / cu128) + `pip install --no-deps` 增量装
moge / utils3d / trimesh / rerun-sdk / pyarrow / rapidocr-onnxruntime(需 `numpy==1.26.4`)。

```bash
ENV=/home/jx/miniconda3/envs/mast3r-slam/bin/python
```

- **感知模型**(HF 缓存): GroundingDINO-base、SAM2-hiera-large、MoGe-2-vitl
- **OCR**: RapidOCR(PP-OCRv4 中英文，CPU)
- **VLM**: 局域网 Qwen3.5-35B-A3B(vLLM，多模态，`http://<host>:8299/v1`)

### 启动平台(推荐)

```bash
cd /home/jx/codes/SuperSemanticMap
HF_HUB_OFFLINE=1 all_proxy= $ENV scripts/nav_server.py 9091
```

浏览器打开 **http://127.0.0.1:9091/**，三个 Tab:

| Tab | 功能 |
|---|---|
| **增量建图** | 填数据路径 + 地图名 → 开始建图，点云 / 实例框 / 区域色块**实时渲染**；可随时**停止**(收尾导出已建的部分地图，导航可直接加载)；下方**「已建地图」**列表一键**设为当前**导航地图 / **删除**(清空该图全部数据) |
| **可视化导航** | 输入自然语言("带我去晟和新能源") → VLM 在 4D 场景图上接地 → 机器人沿**发光路线**导航；点实例/标牌查看**观测图 + Qwen 空间描述**；自由 / 第三人称 / 第一人称三视角 |
| **节点区域管理** | 实例 / 文字标牌 / 区域的增删改查 |

### 命令行(离线 / 调试，可选)

```bash
$ENV scripts/verify_extrinsics.py               # 外参/内参三重验证
HF_HUB_OFFLINE=1 $ENV scripts/run_mapping.py    # 全量建图 → outputs/*.rrd (Rerun 可视化)
$ENV scripts/mine_signs.py                       # 独立挖掘文字标牌(复用深度缓存, ~5min)
all_proxy= $ENV scripts/grow_regions.py          # 独立区域生长(~5-8min)
$ENV scripts/query_vlm.py "go to the chair next to the door"   # 自然语言接地演示
```

---

## 📂 项目结构

```
supersemanticmap/          # 核心库
  dataset.py               数据加载: VIO SE3 插值 + 外参 + MoGe 深度缓存
  perception.py            GroundingDINO + SAM2 开放词表检测/分割
  tracker.py               混合 Kalman + 3D→2D 运动补偿跟踪
  instance_map.py          实例 3D 地图 + 概率几何一致性 + 贝叶斯语义融合
  scene_graph.py           4D 场景图 (空间边 + 时间边) + 文本序列化
  pipeline.py              主管线: 位姿 → 时空实例关联 → 在线地图更新
  online.py                ★ 在线同步: 区域生长 / OCR 标牌 / 实例描述 与建图并行
  text_signs.py            OCR 门牌/公司名 → 3D 反投影 → 跨帧聚类 → sign 实例
  vlm_region.py            VLM 逐帧"空间身份连续性"判定 → 区域生长
  vlm.py                   4D 场景图 × VLM 语言接地与路点生成
  navigation.py            BEV 可通行栅格 + A* 多段规划
  nav_export.py            导出 navmap bundle → outputs/navmap/
  viz_rerun.py             Rerun 可视化
scripts/
  nav_server.py            ★ 平台后端 (建图/导航/管理 API + 多地图管理，标准库 http.server)
  build_map.py             交互建图子进程 (实时快照 dump + SIGTERM 优雅停止导出)
  finalize_signs.py        标牌清理: 反射鬼影去重 + 注入 known_signs + VLM 语义目的地过滤
  run_mapping / mine_signs / grow_regions / describe_instances / ...   命令行工具
web/
  index.html               三 Tab 平台外壳 (iframe)
  build.html               增量建图 (实时 three.js 渲染 + 地图管理)
  nav.html                 可视化导航 (发光路线 + 观测图面板 + BEV 小地图)
  manage.html              节点区域管理 (CRUD)
config/supersemanticmap.yaml   全部参数 (data / perception / tracker / map / semantic / graph / vlm)
```

> `outputs/`(建图产物 / 深度缓存)与 `third_party/`(MoGe 源码)已在 `.gitignore`，不入库。

---

## 🧩 核心能力详解

### 在线四功能同步(`online.py`)

建图主循环每帧: **区域生长**在主线程同步推进(逐帧 VLM 判定链需顺序，按相机位移抽稀省调用);
**OCR 文字标牌**与**实例空间描述**用线程池异步提交(不阻塞主线程，VLM/OCR 并发)。
OCR 逐帧增量累积(`OCR_EVERY=2`)，收尾直接聚类，不做全量重挖。建图完成或**中途停止**都走
同一收尾: 导出 navmap → 标牌聚类 + 目的地过滤 → 区域命名归属，两条路径产物一致。

### 开放世界文字标牌(`text_signs.py` + `finalize_signs.py`)

OCR 从 front_1 4K 原图读取墙面/门上的**公司名与门牌号** → 反投影为带文字语义的 3D `sign` 实例
→ 挂进场景图 `SIGN` 节点。支持"带我去晟和新能源公司": 指令 → VLM 模糊匹配 SIGN 文字 →
标牌 3D 位置作路点。关键处理:
- **观测图反查**: 每张标牌记录最高置信 OCR 观测的帧号 + 4K 像素框(`best_stamp` / `best_box`)，
  裁出标牌**真实被看到**的那一帧(而非质心投影，避免玻璃 logo 落到空墙)
- **语义目的地过滤**: Qwen3.5 对 OCR 文字分类，保留公司名/门牌/设施，剔除广告标语/商品品牌/
  证书日期/OCR 碎片(门牌号与设施词无条件保留，VLM 失败则保底全留)
- **反射鬼影去重**(玻璃反光倒影)、**门牌号精确匹配**(2802/2805 不误并)、
  **设施牌**(洗手间/会议室等降门槛)、**吊顶方向牌过滤**(离地 > 2.25m)

### 语义区域生长(`vlm_region.py`)

区域边界**不靠几何切分**，而是逐关键帧问 Qwen3.5-35B VLM "当前所见是否仍在同一物理空间"，
据此生长 / 切换 / 回访。每区域 VLM 给中文空间 Layout 描述并命名(公司名/门牌优先，如
"2807-PHYMI办公区""电梯厅走廊"); **区域切换点 = 连接实例(门/电梯出入口)**; 小走廊碎片并入相邻大走廊。
输出 `regions.json`(name / kind / shape / summary / size_m / cells / members / connections)。
前端以**地面半透明色块 + 大号中文区域名 + 黄色出入口环**呈现，区别于实例线框。

### 交互建图 · 优雅停止 · 多地图管理

`build_map.py` 每 N 帧 `dump_live` 写实时快照(降采样点云 + 实例框 + 进度)，前端轮询增量渲染。
点**停止**发 SIGTERM，子进程捕获后**优雅收尾**导出已建的部分地图(而非直接杀进程留下残缺)，
导航可立即加载。`nav_server` 的 `/api/maps*` 提供**地图列表 / 设为当前导航地图 / 删除**，
建图完成自动 symlink 设为当前图。

### 自然语言导航(`navigation.py` + `web/nav.html`)

指令 → VLM 在 4D 场景图文本上接地(输出 `<answer>实例ID</answer>`) → 取目标 3D 位置 →
**BEV 可通行栅格**(轨迹地面参考 + 障碍带 + 膨胀) 上 **A\* 多段规划** → 逐段路径跟随动画。
路线**走过即抹除、当前段发光**，多目标顺序执行。

---

## 🔩 技术栈与设计选型

| 组件 | 方案 | 说明 |
|---|---|---|
| 位姿 | `/insight/vio_100hz` VIO，SE3 插值 | 100Hz 米制 odometry |
| 深度 | **MoGe-2 度量单目深度** | 无需 LiDAR；每图独立 `depth_cache/`，重复建图命中后近零开销 |
| 内参 | MoGe-2 多帧联合估计，FOV 中值固定 **76.4°** | 无标定文件；重投影一致性验证 |
| 外参 | **R_BC = Rz(180°)**(VIO body x左y上z前 → 光学系) | IMU 重力 + 运动方向 + 重投影残差三重验证 |
| 深度一致性阈值 | **max(0.25m, 0.15·d)** 相对阈值 | 单目深度噪声 ~6% 随距离增长，固定阈值不适用 |
| 检测 / 分割 | GroundingDINO-base + SAM2-hiera-large | 开放词表，可扩类别 |
| VLM | Qwen3.5-35B(局域网 vLLM) | 区域生长 / 空间描述 / 语言接地 / 目的地过滤 |
| OCR | RapidOCR(中英文，CPU) | 开放世界文字标牌 |
| 帧率 | 建图 3.2Hz / 检测 1.6Hz(`map_stride=2`) | front_1 6.35Hz 等比抽帧 |

---

验收细节见 [`ACCEPTANCE.md`](ACCEPTANCE.md)。

# SuperSemanticMap 复现

复现论文 **SuperSemanticMap: A Spatio-Temporal SLAM System for Visual-Language Navigation**
(Zhao, Chen, et al., CMU Robotics Institute)。
数据: YR-ROBOT insight9 0709 包 (办公室, 361s, 30m×24m)。

## 论文 ↔ 代码对应

| 论文模块 | 公式 | 代码 |
|---|---|---|
| Geometric Layer: 位姿 P_t = T_WB·T_BC (3) | (3) | `supersemanticmap/dataset.py` (VIO SE3 插值 + T_BC) |
| 稠密 3D 重建 | — | `instance_map.BackgroundMap` (深度反投影 + 体素哈希) |
| 2D 开放词汇检测/分割 GroundingDINO+SAM2 | — | `supersemanticmap/perception.py` |
| 混合跟踪状态 S_i=[c,s,ċ] | (4) | `supersemanticmap/tracker.py` `Track.S` |
| 3D→2D 运动补偿 ĉ=π(K·P_t⁻¹·X) | (5)(6) | `tracker.Track.predict` (投影先验替换 KF 质心) |
| ByteTrack 式两阶段关联 | — | `tracker.MotionCompensatedTracker.step` |
| 深度残差 Δd = d_proj − D(u) | (7) | `instance_map.geometric_consistency` |
| log-odds 占据更新 | (8) | `instance_map` `logodds_*` |
| 三态逆传感器模型 Observable/Unobservable/Disappeared | (9) | `geometric_consistency` state 1/2/3 |
| 贝叶斯语义融合 (混淆矩阵) | (10) | `Instance.update_semantics` |
| 3D 关联 / 重激活 / 2D→3D 验证 | — | `pipeline._associate_3d` |
| 场景图空间边 On/Beside | IV-C | `scene_graph.SceneGraph.rebuild` |
| 时间边 (轨迹+事件) | IV-C | `Instance.traj` / `Instance.events` / `imap.change_log` |
| 时空序列化 + <answer>ID</answer> 接地 | IV-D | `scene_graph.serialize` / `supersemanticmap/vlm.py` |
| Rerun 可视化 (论文 Fig.3 同款) | — | `supersemanticmap/viz_rerun.py` |
| VLN 导航执行 (waypoint→运动) | IV-D-b/V-G | `supersemanticmap/navigation.py` + `scripts/nav_server.py` + `web/nav.html` |
| 开放世界文字标牌 (OCR, 论文外增强) | 补 VII 局限 | `supersemanticmap/text_signs.py` |
| 区域生长 + VLM Layout 描述 (参考 LiveSemMap) | 论文外增强 | `supersemanticmap/vlm_region.py` |
| 实例观测图 + Qwen 空间描述 | 论文外增强 | `scripts/describe_instances.py` |
| 3-tab 平台 (建图/导航/管理) | 论文外增强 | `web/index.html` + `build.html` + `manage.html` |
| 交互式增量建图 (实时进度) | 论文外增强 | `scripts/build_map.py` + `pipeline.dump_live` |

### 导航执行的复现依据

论文正文只写到 "3D goal coordinates for the navigation stack"。经查官方生态
(前身仓 `gfchen01/semantic_mapping_with_360_camera_and_3d_lidar` README 指明
运行于 `jizhang-cmu/autonomy_stack_mecanum_wheel_platform`)，实机链路为:
VLM 质心 waypoint → `/way_point` → CMU base_autonomy (terrain_analysis 可通行性
+ 运动原语 local planner + pathFollower)，远目标经 far_planner 全局路由；
多段指令 = 顺序逐个发 waypoint。本复现的离线等价实现:
BEV 可通行栅格 (轨迹地面参考+障碍带+膨胀) ≈ terrain_analysis 自由空间,
A* 全局规划 ≈ far_planner 路由, 逐段路径跟随动画 ≈ 顺序 waypoint + pathFollower。

### 开放世界文字标牌导航 (论文外增强)

论文 VII 承认系统依赖预定义 prompt 列表、无法识别开放世界文字实体。`text_signs.py`
用 OCR (RapidOCR 中英文) 从 front_1 4K 原图读取墙面/门上的**公司名与门牌号**,
反投影为带文字语义的 3D `sign` 实例 (`scripts/mine_signs.py` → `outputs/navmap/signs.json`),
挂进场景图 (`SIGN` 节点带 `text=`)。VLM 据此支持"带我去晟和新能源公司"式导航:
指令 → 模糊匹配 SIGN 文字 → 该标牌 3D 位置作为路点。
处理了玻璃反光倒影(高度过滤)、竖排春联装饰(长宽比过滤)、同名门牌深度跳变(后合并)、
**玻璃反射鬼影**(全局同名去重: 文字相似但异处的少观测簇=反射/OCR错字, 丢弃, 如"榆德人力集团"→"翰德"反射)、
**门牌号误并**(纯数字门牌 2802/2805 精确匹配不模糊)、**设施牌**(洗手间/电梯/会议室等吊高处的降门槛+放宽高度)。
0709 数据挖出 34 个标牌: 翰德人力集团 / 晟和新能源 / PHAYMI(即 PHYMI 玻璃门 logo) /
2802~2809 门牌号 / 女洗手间 / 会议室 / 强电井 / 悦尔公益 等。电梯是无文字金属门, 由 GDINO
的 elevator 类别检测(几何实例)。运行 `python scripts/mine_signs.py` 生成 (复用深度缓存, ~5min, 不需重新建图)。

### 区域生长 + VLM 空间 Layout 描述 (参考 LiveSemMap, 论文外增强)

`vlm_region.py` 参考 LiveSemMap 的 VLM 区域生长: **区域边界不靠几何切分, 而是逐关键帧
问 Qwen3.5-35B VLM (8299, guided json + enable_thinking=False + 绕代理) "当前所见是否
仍在同一物理空间"**, 据此生长/切换/回访区域。每区域 Qwen 给出中文空间 Layout 描述
(布局/围合/功能/大小) 并命名 (公司名/门牌优先, 如"2807-PHYMI办公区""电梯厅走廊");
**区域切换点 = 连接实例(门/电梯出入口)**; 小走廊碎片并入相邻大走廊。适配 SuperSemanticMap 单目
(只用 front_1 前视图, 无 4 环视)。输出 `outputs/navmap/regions.json`:
每区域含 name/kind/shape/summary/size_m/area_m2/cells/members(实例及其在区域内方位)/color,
connections 含出入口实例。运行 `all_proxy= python scripts/grow_regions.py` (~5-8min)。
前端以**地面半透明彩色色块 + 大号中文区域名 + 黄色出入口环**呈现 (区别于实例线框)。

## 与论文的传感器差异 (数据包决定, 均为等效替代)

| 项 | 论文 | 本复现 | 原因 |
|---|---|---|---|
| 位姿 | SuperOdometry (LVI) | 数据包 `/insight/vio_100hz` VIO 插值 | 同为米制 odometry 源; SuperOdometry 不适用于无 LiDAR 的包 |
| 深度 D_t | Livox Mid-360 LiDAR | MoGe-2 度量单目深度 (front_1) | 包内无 LiDAR/深度话题 |
| 内参 | 已标定 | MoGe-2 多帧联合估计 FOV 取中值固定 (76.4°) | 包内无标定; 已用重投影一致性验证 |
| 外参 T_BC | 已标定 | R_BC=Rz(180°) (VIO body x左y上z前 → 光学系), 由 IMU 重力 + 运动方向 + 重投影残差三重验证 | 包内 tf 不含 front_1 |
| τ_ε | LiDAR 级固定阈值 | max(0.25m, 0.15·d) 相对阈值 | 单目深度噪声 ~6% 随距离增长 |
| 帧率 | 分割1Hz/建图3Hz/图5Hz | 检测1.6Hz/建图3.2Hz/图3.2Hz | front_1 仅 6.35Hz, 等比适配 |
| VLM | Gemini 2.0 Flash | Qwen3.5-35B (局域网 vLLM) | 离线环境 |

## 运行

```bash
ENV=/home/jx/miniconda3/envs/mast3r-slam/bin/python
$ENV scripts/verify_extrinsics.py            # 外参/内参验证
HF_HUB_OFFLINE=1 $ENV scripts/run_mapping.py # 全量建图 → outputs/supersemanticmap.rrd
$ENV scripts/render_preview.py               # 若干时刻 2D 检测叠加图 → outputs/preview/
$ENV scripts/query_vlm.py "go to the chair next to the door"   # VLN 接地
bash scripts/serve_web.sh                    # 可视化页面 (浏览器打开提示的地址)
```

验收细节见 `ACCEPTANCE.md`。

环境: conda `mast3r-slam` (torch2.8/cu128) + `pip install --no-deps` 增量装
moge/utils3d/trimesh/rerun-sdk/pyarrow (见 `third_party/MoGe`)。
模型: GroundingDINO-base, SAM2-hiera-large, MoGe-2-vitl (HF 缓存)。

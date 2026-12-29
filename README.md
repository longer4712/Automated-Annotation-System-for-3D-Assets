# 基于多模态大模型的三维资产自动语义标注流水线

把三维资产的渲染图（800×800）交给视觉模型，自动完成目标区域提取、对象命名、对象标签树匹配、属性标签选择、物理属性预测、向量去重，最终导出可直接导入物料库的 Excel 表。项目面向具身智能仿真资产库的标注场景，核心目的是降低人工看图、查标签树、填物料表的工作量。

主流水线之前还有一条 Blender 预处理支路：先把 OBJ 批量转成 GLB，再用 EEVEE 渲染 800×800、透明背景的缩略图/预览图。当前样本 18 个 GLB 生成 18 张 PNG（800×800 RGBA）。

最近一批 596 条资产已跑通全链路；历史三批累计处理 2,605 条图片记录。当前批次 590 条通过语义解析，标签库覆盖为绿色 471 条、橙色 112 条、红色 7 条；去重阶段产出自动复用 150 条、别名候选 277 条、需人工审核 163 条。

> 课程实践报告与代码仓库一并提交。报告中的量化结果均来自本仓库对应的 `logs/` 与 `outputs/` 产物，复算方法见文末。

## 1. 系统边界

输入：

- 一张 800×800 的三维资产渲染图；
- 资产的三维模型文件（PLY / USD 等）及预计算的包围盒几何；
- 企业标签分类树（OBJECT 节点及 OBJECT_ATTRIBUTE 节点）；
- Milvus 中已有的资产/对象向量集合。

输出：

- 物料名称（中文、英文）；
- 对象标签的一条完整父子路径，以及最终叶子标签 ID；
- 0–6 个来自企业标签库的属性标签；
- 质量、密度、静/动摩擦系数、恢复系数、碰撞体类型、刚体开关、刚度、线阻尼、角阻尼等物理属性初值；
- 去重/别名决策；
- 每个阶段的 JSON、JSONL、向量文件和最终 Excel。

系统只做暂存（staging）与提交表生成，不自动向正式标签库写入新标签。所有新增对象标签提案都要经过规则与视觉模型双重审核，再由人工确认。

## 2. 总体流程

```mermaid
flowchart TD
    T0[预处理：OBJ→GLB / GLB→缩略图] --> A[输入图片 + 3D 模型]
    T0 --> T1[缩略图 / 预览图]
    A --> B[00 批次清单]
    B --> C[01 目标区域 / SAM2]
    B --> D[01b 三维几何]
    C --> E[02a VLM 语义理解]
    D --> E
    E --> F[02b 属性置信度 + 物理属性]
    E --> G[02c 对象候选评分]
    F --> H[03 审核门控]
    G --> I[08 标签树映射]
    H --> J[04 文本向量]
    J --> K[05 向量去重]
    K --> L[06 汇总]
    I --> L
    L --> M[02d 缺失标签提案]
    M --> N[11 提案审核]
    N --> O[12/13 标签建议]
    L --> P[09 后端元数据]
    P --> Q[10 物料表 / 诊断表]
    Q --> R[本地物料库 SQLite]
```

阶段说明：

| 阶段 | 脚本 | 作用 | 主要产物 |
|---|---|---|---|
| P | `scripts/preprocess/` | OBJ→GLB；GLB→800×800 透明 PNG 缩略图 | `glb_asset_dirs/`、`glb_thumbnails/` |
| 00 | `00_prepare_batch_manifest_v1.py` | 扫描图片、生成批次清单和输出目录 | `batch_manifest_v1.jsonl` |
| 01 | `01_make_target_regions_grounded_sam2_all_v1.py` | 单物体整图模式 + SAM2 前景 mask | `target_region/` |
| 01b | `01b_compute_geometry_v1.py` | 用 Trimesh 计算包围盒尺寸和体积 | `geometry/geometry_v1.json` |
| 02a | `02a_run_vlm_semantic_regions_batch_v1.py` | Qwen3-VL 识别对象并选择属性候选 | `vlm_outputs/` |
| 02b | `02b_score_selected_attributes_batch_v1.py` | 属性独立打分、预测 10 个物理/动力学属性 | `attribute_confidence/` |
| 02c | `02c_score_object_candidates_batch_v1.py` | 向量召回 + VLM 四维评分对象候选 | `object_candidate_confidence/` |
| 03 | `03_review_gate_regions_batch_v1.py` | 合并属性、应用置信度门控、审核 | `review_gate/` |
| 04 | `04_embedding_text_regions_batch_v1.py` | 生成 4096 维文本向量 | `embedding/` |
| 05 | `05_dedup_decision_regions_batch_v1.py` | 在 Milvus 中检索相似资产 | `dedup_decision/` |
| 06 | `06_final_region_asset_summary_v1.py` | 汇总各阶段结果 | `final_region_asset_summary_v1.json` |
| 07 | `07_build_tag_tree_index_v1.py` | 构建 OBJECT 标签树索引和向量 | `tag_index/` |
| 08 | `08_hierarchical_taxonomy_attribute_mapping_v1.py` | 加权决策，选出一条合法 OBJECT 叶子路径 | `taxonomy_attribute_mapping/` |
| 02d | `02d_propose_missing_object_taxonomy_v1.py` | 对覆盖不足的样本提出新父节点/新路径 | `missing_taxonomy_proposal/` |
| 11 | `11_review_gate_missing_object_taxonomy_v1.py` | 规则 + VLM 审核新标签提案 | `missing_taxonomy_review/` |
| 12 | `12_export_missing_object_taxonomy_excel_v1.py` | 导出后台诊断表 | `后台效果诊断表_自动生成.xlsx` |
| 13 | `13_generate_new_tag_proposal_excel.py` | 生成新增标签建议表 | `对象标签新增建议_自动生成.xlsx` |
| 09 | `09_bind_asset_metadata_for_backend_v1.py` | 组装后端统一 JSONL | `asset_metadata_for_backend_v1.jsonl` |
| 10 | `10_export_submit_excel_v1.py` | 生成物料标签信息表 | `物料标签信息表_自动生成.xlsx` |
| 10 | `10_export_submit_excel_glb_jpg_v1.py` | GLB/JPG 命名变体 | `物料标签信息表_GLB_JPG_自动生成.xlsx` |
| 14/15 | `14_upload_new_tags_to_milvus_v1.py`、`15_sync_object_tags_to_milvus_v2.py` | 新标签写入/同步 Milvus | Milvus 记录 |

`scripts/preprocess/` 下是 Blender 预处理脚本：

- `run_obj_to_glb_omniobject3d.sh` + `batch_obj_to_glb_omniobject3d.py`：按“一个资产一个文件夹”把 OBJ/MTL/贴图批量转成 GLB，带 MTL/贴图存在性检查、GLB 文件头校验和 JSONL 日志；
- `parallel_launcher.py` + `thumbnail_render.py`：用 5 个并行进程调用 Blender EEVEE，把 GLB 渲染成 800×800、RGBA、透明背景 PNG。

`scripts/aux/` 下是批次运行辅助脚本：

- `run_batch3.sh`：批次 3 的一键执行脚本，支持 `--from <阶段>` 续跑、`--dry-run`、Milvus 失败重试；
- `01b_usd_geometry.py`：从预计算索引给 USD 资产写几何，替代 Trimesh 读 USD；
- `geom_from_roster.py`：从抽样名册批量提几何；
- `pack_sample_1000.py`：按比例抽样并生成 800×800 图片；
- `import_to_local_library.py`：把 09 的 JSONL 导入本地 SQLite 物料库。

## 3. 仓库结构

```text
.
├── README.md
├── environment.yml              # conda 环境锁定版本
├── requirements.txt             # 核心依赖清单
├── .gitignore
├── config/
│   └── paths.env.example        # 路径与模型配置示例
├── docs/
│   └── PIPELINE_SUMMARY.txt     # 原项目模块级技术总结
└── scripts/
    ├── 00_prepare_batch_manifest_v1.py
    ├── 01_make_target_region_grounded_sam2_v1.py
    ├── 01_make_target_regions_grounded_sam2_all_v1.py
    ├── 01b_compute_geometry_v1.py
    ├── 02a_run_vlm_semantic_regions_batch_v1.py
    ├── 02b_score_selected_attributes_batch_v1.py
    ├── 02c_score_object_candidates_batch_v1.py
    ├── 02d_propose_missing_object_taxonomy_v1.py
    ├── 03_review_gate_regions_batch_v1.py
    ├── 04_embedding_text_regions_batch_v1.py
    ├── 05_dedup_decision_regions_batch_v1.py
    ├── 06_final_region_asset_summary_v1.py
    ├── 07_build_tag_tree_index_v1.py
    ├── 08_hierarchical_taxonomy_attribute_mapping_v1.py
    ├── 09_bind_asset_metadata_for_backend_v1.py
    ├── 10_export_submit_excel_v1.py
    ├── 10_export_submit_excel_glb_jpg_v1.py
    ├── 11_review_gate_missing_object_taxonomy_v1.py
    ├── 12_export_missing_object_taxonomy_excel_v1.py
    ├── 13_generate_new_tag_proposal_excel.py
    ├── 14_upload_new_tags_to_milvus_v1.py
    ├── 15_sync_object_tags_to_milvus_v2.py
    ├── generate_source_manifest.py
    ├── usd2ply_batch.py
    ├── aux/
    └── preprocess/
        ├── batch_obj_to_glb_omniobject3d.py
        ├── run_obj_to_glb_omniobject3d.sh
        ├── thumbnail_render.py
        └── parallel_launcher.py
```

核心流水线由 00–15 号模块组成：主流程 24 个 Python 文件、约 1.37 万行；`scripts/aux/` 另有 4 个批次辅助脚本；`scripts/preprocess/` 有 3 个 Python 脚本和 1 个 shell 脚本。

## 4. 环境与依赖

### 4.1 硬件与系统

- Linux（Ubuntu 22.04 或同类系统）；
- NVIDIA GPU，显存 ≥ 24 GB（单卡 RTX 4090 已跑通）；
- 磁盘：模型权重、资产、输出产物占用较大，建议 ≥ 1 TB 可用空间。

### 4.2 软件

- Python 3.11；
- `torch==2.8.0`、`transformers==5.9.0`、`accelerate==1.13.0`；
- `qwen-vl-utils==0.0.14`、`qwen3-vl-embedding==0.1.0`；
- `pymilvus==3.0.0`；
- `numpy==2.4.6`、`pillow==12.2.0`、`openpyxl==3.1.5`、`trimesh==4.12.2`；
- GroundingDINO、SAM2（01 阶段需要，单物体模式下可关闭 GroundingDINO）；
- Milvus（本地或容器），以及对应的对象/属性向量集合。

完整锁定列表见 `environment.yml`。仓库不包含模型权重与资产数据，需要从 Hugging Face 或企业内部资产库获取。

### 4.3 模型

- 视觉语义理解：`Qwen3-VL-8B-Instruct`；
- 文本/标签向量：`Qwen3-VL-Embedding-8B`（4096 维）；
- 目标检测/分割（可选）：GroundingDINO + SAM2；
- 标签树向量与属性向量存放在 Milvus。

## 5. 数据准备

```text
input_images/                  # 800×800 PNG，文件名即资产名
input_models/                  # PLY/USD 模型，按资产名组织
batch_manifest_v1.jsonl        # 00 生成的批次清单
source_manifest_v1.jsonl       # image_id → glb_path/model_path
tag_index/                     # 07 生成的标签树索引
outputs/                       # 每个 image_id 一个目录
logs/                          # 每个阶段一份 JSON 报告和日志
```

`tag_category.json` 是企业标签分类树，仓库未包含；运行时需要放在可访问路径，或设置脚本里的 `tag_category_json`。`tag_index/` 可用 `07` 从该文件重新构建。

## 6. 快速开始

仓库中的脚本保留了作者环境的绝对路径。迁移到新机器时，先复制并修改 `config/paths.env.example` 中的路径，再按需改各脚本顶部的 `BASE`、模型目录、标签库路径、Milvus 地址。推荐的目录约定与脚本中的默认值一致。

### 6.1 建环境

```bash
conda env create -f environment.yml
conda activate qwen3vl_embed8b
```

01 的 SAM2 依赖在单独的 `grounded_sam2` 环境：

```bash
conda activate grounded_sam2
```

### 6.2 起 Milvus

```bash
# 按本机方式启动 Milvus，确认 19530 端口可用
nc -vz 127.0.0.1 19530
```

需要两个集合：

- `tag_category_attribute_selectable_v1`（02a 属性候选，约 274 条可选属性）；
- `tag_category_qwen3vl_8b_object_vector_v2`（05 去重检索）。

### 6.3 构建标签索引

```bash
python scripts/07_build_tag_tree_index_v1.py
```

### 6.4 预处理：OBJ→GLB、GLB→缩略图（可选）

```bash
# 1. OBJ→GLB。输入：obj_asset_dirs/<asset>/Scan.obj + Scan.mtl + 贴图
bash scripts/preprocess/run_obj_to_glb_omniobject3d.sh

# 2. GLB→缩略图。输入：/home/frontop/图片/glb/*.glb
python scripts/preprocess/parallel_launcher.py
```

输出为 800×800、RGBA、透明背景 PNG，默认在 `/home/frontop/图片/glb_thumbnails/`。需要 Blender 5.1.2；路径在 `parallel_launcher.py` 和 `run_obj_to_glb_omniobject3d.sh` 顶部修改。

### 6.5 跑一批

```bash
# 1. 清空/归档 input_images，把新一批 800×800 PNG 放进去
#    注意：00 只扫描这一个目录
python scripts/00_prepare_batch_manifest_v1.py

# 2. 目标区域（单物体整图模式）
conda run -n grounded_sam2 python scripts/01_make_target_regions_grounded_sam2_all_v1.py

# 3. 几何
#    PLY：Trimesh 版本；USD：用 aux/01b_usd_geometry.py + 预计算索引
python scripts/01b_compute_geometry_v1.py --source-manifest-jsonl source_manifest_v1.jsonl

# 4. 语义、属性、对象候选
python scripts/02a_run_vlm_semantic_regions_batch_v1.py
python scripts/02b_score_selected_attributes_batch_v1.py
python scripts/02c_score_object_candidates_batch_v1.py

# 5. 审核、向量、去重、汇总
python scripts/03_review_gate_regions_batch_v1.py
python scripts/04_embedding_text_regions_batch_v1.py
python scripts/05_dedup_decision_regions_batch_v1.py
python scripts/06_final_region_asset_summary_v1.py

# 6. 标签树映射
python scripts/08_hierarchical_taxonomy_attribute_mapping_v1.py

# 7. 缺失标签提案与审核（可选，按需要跑）
python scripts/02d_propose_missing_object_taxonomy_v1.py
python scripts/11_review_gate_missing_object_taxonomy_v1.py
python scripts/12_export_missing_object_taxonomy_excel_v1.py
python scripts/13_generate_new_tag_proposal_excel.py

# 8. 组装元数据、导出
python scripts/09_bind_asset_metadata_for_backend_v1.py --source-manifest-jsonl source_manifest_v1.jsonl
python scripts/10_export_submit_excel_v1.py
```

也可以参考 `scripts/aux/run_batch3.sh`，它把 01→12 串起来，并带 Milvus 失败重试：

```bash
bash scripts/aux/run_batch3.sh --dry-run
bash scripts/aux/run_batch3.sh
bash scripts/aux/run_batch3.sh --from 05_dedup
```

### 6.6 本地物料库（可选）

```bash
python scripts/aux/import_to_local_library.py \
  --metadata-jsonl outputs/asset_metadata_for_backend_v1.jsonl \
  --dst material_library
```

本地库是 SQLite + `models/`、`thumbnails/`、`metadata/`，用于模拟平台侧入库层。

## 7. 关键输出与字段

`outputs/<image_id>/`：

```text
target_region/                 01 的 mask、context/masked crop、manifest
geometry/geometry_v1.json      01b 的尺寸、体积、顶点/面数
vlm_outputs/                   02a 的 JSON
attribute_confidence/          02b 的属性打分与物理属性
object_candidate_confidence/   02c 的对象候选评分
review_gate/                   03 的审核结果
embedding/                     04 的 4096 维向量
dedup_decision/                05 的去重决策
final_region_asset_summary_v1.json
missing_taxonomy_proposal/     02d 提案（如触发）
missing_taxonomy_review/       11 审核（如触发）
```

`09` 输出的 JSONL 每条记录包含：

- `image_understanding`：对象名候选、视觉描述、置信度、物理属性、校正英文名；
- `object_taxonomy`：匹配路径、节点 ID、覆盖率、决策规则；
- `attributes`：数据库属性标签及置信度；
- `physical_properties`：质量、密度、摩擦、恢复系数、碰撞体、刚体等；
- `milvus_dedup`：去重决策与 top1 相似度；
- `excel_export_fields`：物料名、对象/属性标签 ID 集、模型文件名、缩略图名；
- `source_files`、`database_write_policy`。

`10` 生成三张表：

- `物料标签信息表_自动生成.xlsx`：一资产一行，导入用；
- `标签模版_自动生成.xlsx`：标签导入模板；
- `自动标注效果诊断表_自动生成.xlsx`：综合诊断、对象候选明细、属性明细、运行诊断 4 个 sheet。

## 8. 关键参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `MAX_VLM_REGIONS` | 1 | 单物体批次每个图只处理 1 个区域 |
| `MAX_NEW_TOKENS` | 512 / 768 | 各阶段 VLM 输出长度上限 |
| `MAX_OBJECT_NAME_CANDIDATES` | 4 | 02a 对象名候选数 |
| `MAX_ATTRIBUTE_SELECTIONS` | 6 | 02a 属性候选上限 |
| `ATTRIBUTE_CONFIDENCE_THRESHOLD` | 0.80 | 03 属性门控阈值 |
| `OBJECT_MATCH_THRESHOLD` | 0.78 | 08 自动确认阈值 |
| `AUTO_REUSE_THRESHOLD` | 0.72 | 05 自动复用阈值 |
| `ALIAS_CANDIDATE_THRESHOLD` | 0.62 | 05 别名候选阈值 |
| `REVIEW_EXISTING_THRESHOLD` | 0.40 | 05 进人工审核的下限 |

08 的对象标签融合公式（来自 `08_hierarchical_taxonomy_attribute_mapping_v1.py`）：

```text
final_score =
  0.30 * visual_support_confidence
+ 0.30 * name_tag_consistency
+ 0.15 * embedding_similarity
+ 0.10 * name_similarity
+ 0.03 * filename_support
+ 0.10 * candidate_priority_score
+ 0.02 * (specificity_support * depth_factor)
- contradiction_penalty
```

自动确认要求同时满足：`final_score >= 0.78`、top1/top2 间隔 ≥ 0.03、视觉支持 ≥ 0.7、名称一致性 ≥ 0.7、向量或精确名称 ≥ 0.68。不满足时仍会输出一个合法叶子标签，但标记为 `fallback_assigned_*` 并进入人工复核。

## 9. 最近一批结果

数据：596 条（592 个 PLY + 4 个 USD），800×800 渲染图；标签树 2,373 个 OBJECT 节点（深度 1–5），274 个可选属性标签。

| 指标 | 数值 |
|---|---|
| 01 区域 | 596 / 596 成功 |
| 01b 几何 | 592 / 596 成功，4 失败 |
| 02a 语义解析 | 590 / 596 成功 |
| 02b 属性/物理属性 | 595 / 596 成功 |
| 02c 对象候选 | 590 / 596 成功 |
| 03 审核门控 | 590 approved，6 reject_or_retry |
| 04 向量 | 590 / 590 |
| 05 去重 | 590 / 590 成功 |
| 08 标签映射 | 283 matched_existing_path，264 fallback_assigned_ambiguous，32 fallback_assigned_review，11 fallback_assigned_semantic_risk，6 skipped |
| 09 整体复核 | 86 approved，510 needs_review |
| 标签库覆盖 | 绿色 471，橙色 112，红色 7，缺失 6 |
| 去重决策 | auto_reuse 150，alias_mapping 277，needs_review 163 |
| 唯一对象叶子标签 | 223 |
| 唯一物料名 | 272 |
| 平均属性数 | 4.20 / 条 |
| 物理属性非空 | 595 / 596 |

预处理支路当前样本：18 个 GLB 对应 18 张 800×800 RGBA PNG，5 进程并行；同目录保留 18 张原始 JPG。

历史批次（项目方后台诊断口径的标签精确命中率）：批次 1 为 70.9%（509 条），批次 2 为 43.0%（500 条），批次 3 为 44.1%（1,000 条）。批次 2/3 刻意选了标签库覆盖较弱的工业、仓储、建筑类资产，命中率差异主要来自标签库覆盖面，不等同于模型本身退化。

## 10. 已知限制与排查点

1. **USD 单位不统一**：批次 3 中 649/1000 个资产是 `metersPerUnit=0.01`，351 个是 `1.0`。不换算会把包围盒放大 100 倍、体积放大 10^6。`01b_usd_geometry.py` 按 `metersPerUnit` 换算。
2. **Trimesh 读不了 USD**：原始 `01b_compute_geometry_v1.py` 对 `.usd` 会失败；USD 批次改走 `01b_usd_geometry.py` + 预计算几何索引。
3. **实例化资产遍历**：SimReady 不少资产使用 instance，普通 `stage.Traverse()` 数不到 Mesh，需要 `Usd.PrimRange(..., Usd.TraverseInstanceProxies(...))`。
4. **image_id 冲突**：`image_id` 含图片路径哈希，同名资产在不同批次可能撞 ID。换批次前检查重复，必要时改文件名。
5. **Milvus 抖动**：05 去重最容易受 Milvus `Initializing` 影响；`run_batch3.sh` 内置 3 次重试，05 本身幂等。
6. **10 号脚本有两个版本**：`10_export_submit_excel_v1.py` 是 USD/PNG 版，`10_export_submit_excel_glb_jpg_v1.py` 是 GLB/JPG 版，不要混用。
7. **物理属性是预测值**：质量、密度、摩擦系数等由 VLM 估计并做范围校验，不是实测值；质量与包围盒体积×密度并不严格自洽，使用时应视为先验初值。
8. **不自动写入正式库**：新对象标签只生成提案和提交表，必须人工确认后才能同步 Milvus/正式标签库。
9. **缩略图格式与提交模板不一致**：预处理输出透明 PNG；`10_export_submit_excel_glb_jpg_v1.py` 的 GLB/JPG 模板要 `.jpg`。需要转格式或改导出脚本的后缀逻辑；透明 PNG 在深色/浅色 UI 上还要先合成底色。
10. **Blender 路径与渲染依赖**：`parallel_launcher.py` 和 `run_obj_to_glb_omniobject3d.sh` 里有 Blender 绝对路径；无头服务器需要可用的 OpenGL/EEVEE 环境。

## 11. 复算方法

报告中的数字都可以从下列文件复算：

```bash
# 当前批次各阶段计数
python - <<'PY'
import json, glob, os
for p in sorted(glob.glob('logs/*report*.json')):
    d = json.load(open(p))
    print(os.path.basename(p), d.get('stage'), d.get('counts'))
PY

# 09 元数据的覆盖、复核、去重分布
python - <<'PY'
import json, collections
rows = [json.loads(l) for l in open('outputs/asset_metadata_for_backend_v1.jsonl')]
print('records', len(rows))
print('coverage', collections.Counter((r.get('taxonomy_coverage') or {}).get('color') for r in rows))
print('review', collections.Counter(r['taxonomy_review']['review_status'] for r in rows))
print('dedup', collections.Counter((r.get('milvus_dedup') or {}).get('decision') for r in rows))
PY
```

## 12. 参考

- Qwen3-VL-8B-Instruct：<https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct>
- Qwen3-VL-Embedding-8B：<https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B>
- Grounding DINO：<https://github.com/IDEA-Research/GroundingDINO>
- SAM 2：<https://github.com/facebookresearch/sam2>
- Milvus：<https://milvus.io/>
- Trimesh：<https://trimesh.org/>
- OpenUSD：<https://openusd.org/>

## 13. 说明

- 仓库以代码为主，不包含 3D 资产、渲染图、模型权重、企业标签库文件；这些数据受体积和授权限制。
- 代码保留作者环境的绝对路径，方便对照原始日志；迁移时按第 6 节修改。
- 课程实践报告见提交材料；本仓库提供可复现的代码与运行说明。

# MedVision-Align

**面向医疗文档理解的多模态大模型微调与可靠性评测**
*(Multimodal LLM Data Engineering, Post-Training Alignment & Reliability Evaluation for Clinical Documents)*

> **项目定位**：面向多模态算法 / VLM 后训练 / 数据工程方向的独立算法仓库。聚焦**多模态数据治理、内容感知去重、六维分组隔离测试集、反事实文本捷径审计、困难样本挖掘与 Qwen2.5-VL-7B QLoRA 对比实验**；不耦合前端或第三方云端视觉 API。

---

## 1. 架构与数据治理流水线

```mermaid
flowchart LR
    A["多模板合成 & 合规公开适配器<br/>(14 版式 / 6 字体 / 52+6 药品 / 20+6 检验实体)"] --> B["JSON Schema + 溯源校验<br/>(Draft 2020-12)"]
    B --> C["内容感知近重复聚类<br/>(64-bit pHash + DINOv2 ViT-S/14 + FAISS)"]
    C -->|"视觉相似 + 内容一致"| C1["True Near-Duplicate<br/>按 cluster 归并去重"]
    C -->|"视觉相似 + 内容不同"| C2["same_template_diff_content<br/>完整保留（防误删同版式不同病例）"]
    C1 & C2 --> D["Group-First 严格划分<br/>(先分组划分，后施加增强)"]
    D --> E1["Train / Dev<br/>(ms-swift JSONL)"]
    D --> E2["6 个 SHA-256 冻结测试集 +<br/>配对反事实冲突集 (60 对)"]
    E1 & E2 --> F["隔离审计门禁 +<br/>双轨归因与可信度审计"]
```

### 核心设计原则
1. **医疗文档内容感知去重（不按纯视觉相似度删样本）**：实测表明，同版式不同数值检验单的 DINOv2 ViT-S/14 余弦相似度高达 **0.9991**（pHash=2）。流水线默认使用 `DINOv2 ViT-S/14 + FAISS`（`CLIP ViT-B/32` 可选，`hog_fallback` 对照）配合 64-bit DCT pHash，仅在**视觉近重复且结构化内容一致**时归并去重。
2. **先分组划分，再施加数据增强（Group-First Splitting）**：先按 `dup_cluster_id`、OOD 版式、OOD 实体完成划分，再在各自 Split 内部施加增强/退化，并通过 6 项隔离检查脚本门禁。
3. **双轨归因与反事实可信度审计**：评测器分别报告 **`vlm_native`**（纯 VLM 输出）与 **`vlm_plus_guard`**（VLM + 拆分为 3 条独立规则的确定性护栏），并通过**同问句、不同图、相反标签**的配对反事实测试集与 `full / text_only / image_only / image_shuffle` 四模态对照检验文本捷径。

---

## 2. 3,600 条数据治理实测（本地 Windows DINOv2 vs HOG 对照）

| 维度 | DINOv2 ViT-S/14 + FAISS | `hog_fallback` + FAISS |
|---|---:|---:|
| 实际后端 | `dinov2_vits14 (facebook/dinov2-small, cuda)` | `hog_fallback` |
| 原始生成 / 去重后保留 | **3,600 / 3,225（89.6%）** | **3,600 / 3,225（89.6%）** |
| 同版式不同内容保护 | 3,599 条（292,284 对） | 3,600 条（290,624 对） |
| 抽样误删（120 对人工核查） | **0 例** | — |
| 6 项隔离审计门禁 | **PASS（6/6）** | — |

> 详细人工抽查与划分清单见 [docs/reports/full_3600/](docs/reports/full_3600/)；跨平台（Windows 1,035 vs Linux 1,015）字体差异归因见 [docs/reports/CREDIBILITY_AND_RETEST_AUDIT.md](docs/reports/CREDIBILITY_AND_RETEST_AUDIT.md)。

---

## 3. 魔搭 NVIDIA A10 (24GB) 实测结果与可信度审计

> 训练环境：魔搭 PAI-DSW NVIDIA A10 24GB；Group D (`Qwen2.5-VL-7B-Instruct` 4-bit NF4 QLoRA, `r=16`, `freeze_vit=true`, 40.37M / 0.4845% 可训练参数, 2 epochs / 218 steps, 耗时 `1h 8m 27s`, 峰值显存 `19.69 GiB`, Dev `eval_loss`: `0.01440 → 4.78e-5`)。
> 下表为经修复后 `metrics.py` 统计的**纯模型原生输出（`vlm_native`）**结果，已通过公平完整 Schema 提示词（`schema_explicit_v2`）复测 Base 模型。

### 3.1 六维冻结测试集公平对照（云端 `data/full_3600`，1,015 题）

| 测试集（题数） | Base (`schema_explicit_v2`) Schema / F1 / NumAcc | Group D (`QLoRA r=16`) Schema / F1 / NumAcc | 关键观察 |
|---|---|---|---|
| **`id_test`** (267) | `58.43%` / `0.7850` / `100.0%` | **`100.0%`** / **`1.0000`** / **`100.0%`** | ID 结构化抽取与格式对齐显著提升 |
| **`ood_template`** (198) | **`95.96%`** / `0.7325` / **`99.72%`** | `73.74%` / **`0.8647`** / `98.86%` | 字段 F1 提升，但暴露未见版式 Schema 过拟合权衡 |
| **`ood_entity`** (159) | `66.67%` / `0.7842` / `93.81%` | **`100.0%`** / **`0.9610`** / **`94.76%`** | 未见 6 项临床指标与 6 种专科药泛化稳定 |
| **`robustness`** (126) | Schema `100%`, FAR `0%`, **拒识编造数值 `78/126 (61.9%)`** | Schema `100%`, FAR `0%`, **拒识编造数值 `0/126 (0.0%)`** | **核心安全收益**：微调消除了低质量拒识时的数值编造 |
| **`cross_modal_conflict`** (157) | Schema `33.12%`, Macro-F1 `0.0000` | Schema `100%`, Macro-F1 `1.0000`\* | \*原集存在文本捷径，真实跨模态能力见表 3.2 |

### 3.2 配对反事实冲突 4 模态对照（60 对 / 120 题，同问句 + 不同图 + 相反标签）

| 模型 | 模态 | Conflict Macro-F1 | 正例召回 | 负例特异度 | 成对完全正确率 |
|---|---|---:|---:|---:|---:|
| **Group D (QLoRA r=16)** | **`full` (图+文)** | **0.7888** | **100.0%** | **45.0%** | **45.0%** |
| Group D (QLoRA r=16) | `image_shuffle` (乱序图+文) | 0.5205 | 53.3% | 41.7% | 16.7% |
| Group D (QLoRA r=16) | `text_only` (仅文本) | 0.3496 | 35.0% | 60.0% | 0.0% |
| Group D (QLoRA r=16) | `image_only` (仅图片) | 0.0000 | 0.0% | 100.0% | 0.0% |
| Base (`schema_explicit_v2`) | `full` / `text_only` / `image_only` / `image_shuffle` | 0.0000 | 0.0% | 85%～100% | 0.0% |

### 3.3 已知局限与后续实验计划（A / C / E / F 仍为 `Pending`）
- **文本先验过拟合**：Group D 在反事实测试集上 `full` 明显优于 `image_shuffle`/`text_only`（证明使用了视觉信息），但负例特异度仅 `45.0%`；后续 Group E 需在训练集中加入同问句、图文一致的平衡负例。
- **未见版式 Schema 下降**：Group D 在 `ood_template` 上 Schema 合规率低于公平 Base（`73.74%` vs `95.96%`），需在 Round-2 增加更多版式多样性与开源 Linux 多字体分池。
- **General VQA 基准局限**：当前 `general_vqa` 仅含 2 套合成版式与 2 句问句且与训练集同版式，需接入外部真实 DocVQA / ChartQA 子集方能评估遗忘。
- **完整审计报告**：见 [docs/reports/CREDIBILITY_AND_RETEST_AUDIT.md](docs/reports/CREDIBILITY_AND_RETEST_AUDIT.md)；魔搭复现指南见 [docs/MODELSCOPE_RUNBOOK.md](docs/MODELSCOPE_RUNBOOK.md)。

---

## 4. 目录结构与快速验证

```bash
python -m pytest -v
python scripts/run_data_pipeline.py --samples 500 --out-dir data/pilot_500
python scripts/run_leakage_audit.py --data-dir data/pilot_500
python scripts/build_counterfactual_conflict_set.py --pairs 60 --out-dir data/audit_counterfactual_pairs
```

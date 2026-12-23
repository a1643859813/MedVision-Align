# MedVision-Align

**面向医疗文档理解的多模态大模型微调与可靠性评测**
*(Multimodal LLM Data Engineering, Post-Training Alignment & Reliability Evaluation for Clinical Documents)*

> **项目定位**：面向多模态算法 / VLM 后训练 / 数据工程方向的独立算法仓库。聚焦**多模态数据治理、内容感知去重、严格零泄漏六维冻结评测集、困难样本闭环与 Qwen2.5-VL-7B QLoRA 对比实验**；不耦合前端或第三方云端视觉 API，推理能力可作为独立服务供 `medical-multi-agent`（知脉）调用。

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
    D --> E2["6 个 SHA-256 冻结测试集<br/>(ID / OOD-Tpl / OOD-Ent / Robust / Conflict / GenVQA)"]
    E1 & E2 --> F["零泄漏审计门禁<br/>(6 项硬校验，CI 退出码阻断)"]
```

### 核心设计原则
1. **医疗文档内容感知去重（不按纯视觉相似度删样本）**：实测表明，同版式不同数值检验单的 DINOv2 ViT-S/14 余弦相似度高达 **0.9991**（pHash=2）。流水线默认使用 `DINOv2 ViT-S/14 + FAISS`（`CLIP ViT-B/32` 可选，`hog_fallback` 对照）配合 64-bit DCT pHash，仅在**视觉近重复且结构化内容一致**时归并去重；同版式不同临床内容标记为 `same_template_diff_content` 并完整保留。
2. **先分组划分，再施加数据增强（Group-First Splitting）**：先按 `dup_cluster_id`、OOD 版式/字体、OOD 实体完成三方隔离，再在各自 Split 内部施加轻度手机拍摄增强或重度模糊/反光/遮挡退化，彻底杜绝同源增强图跨集泄漏。
3. **低质量图像不丢弃**：Laplacian Variance 与曝光分析用于质量诊断，模糊、反光、遮挡样本全部保留并标注 `LOW_IMAGE_QUALITY`，用于训练模型拒识而非盲猜。
4. **双轨归因评测**：Phase 6 评测器强制分别报告 **`vlm_native`**（纯 VLM 原生输出）与 **`vlm_plus_guard`**（VLM + 确定性规则护栏）及二者差值，严禁将规则层收益误归因给模型微调。

---

## 2. 3,600 条全量数据集实测治理结果（Verified）

以下命令已在本机实测运行并全部通过（退出码 `0`）：

```bash
python scripts/run_dedup_audit.py --samples 3600 --out-dir data/full_3600 --allow-hf-download
python scripts/run_leakage_audit.py --data-dir data/full_3600
python scripts/run_train_qlora.py --exp D_qlora_r16 --data-dir data/full_3600 --dry-run
python scripts/run_eval.py --data-dir data/full_3600 --mode mock_oracle --out-json outputs/mock_oracle_eval_3600.json
python -m pytest -v
```

### 2.1 真实 DINOv2 ViT-S/14 vs `hog_fallback` 去重对照（`data/full_3600`）

| 维度 | DINOv2 ViT-S/14 + FAISS | `hog_fallback` + FAISS |
|---|---:|---:|
| 实际后端 | `dinov2_vits14 (facebook/dinov2-small, cuda)` | `hog_fallback` |
| 向量维度 / 耗时 | 384 维 / 73.81s | 144 维 / ~49s |
| 原始生成样本数 | **3,600** | **3,600** |
| 真实重复丢弃 | 375（精确 0 + 近重复 375） | 375 |
| 同版式不同内容保留 | 3,599 条（292,284 对） | 3,600 条（290,624 对） |
| **去重后有效样本数** | **3,225（保留率 89.6%）** | **3,225（保留率 89.6%）** |
| 人工抽查误删（120 对抽样） | **0 例**（摘要全部完全一致） | — |
| **零泄漏审计门禁** | **PASS（6 / 6 项全过，0 泄漏）** | — |

### 2.2 按任务分布的去重留存统计（`data/full_3600`，DINOv2）

| Task | 原始生成 | 去重后有效 | 丢弃数 | 丢弃率 |
|---|---:|---:|---:|---:|
| `lab_report` | 1,078 | 1,061 | 17 | 1.6% |
| `medication_box` | 779 | 591 | 188 | 24.1% |
| `cross_modal_conflict` | 504 | 453 | 51 | 10.1% |
| `device_reading` | 447 | 357 | 90 | 20.1% |
| `low_quality_reject` | 360 | 360 | 0 | 0.0% |
| `general_vqa` | 216 | 216 | 0 | 0.0% |
| `unit_value_anomaly` | 216 | 187 | 29 | 13.4% |
| **合计** | **3,600** | **3,225** | **375** | **10.4%** |

### 2.3 8 个严格互斥数据集分布（`data/full_3600`）

| Split | 样本数 | 用途与隔离边界 |
|---|---:|---|
| `train` | **1,762** | 训练集（导出 `sft/train_ms_swift.jsonl`，划分后施加轻度手机拍摄增强与低质量拒识退化） |
| `dev` | **428** | 开发集与 Phase 5 困难样本挖掘（绝不接触冻结测试集） |
| `id_test` | **275** | **冻结测试 1**：同分布未见样本（SHA-256 封印） |
| `ood_template` | **205** | **冻结测试 2**：严格未见版式（热敏纸/处方笺/白底LCD）与 OOD 字体（楷体/仿宋/幼圆） |
| `ood_entity` | **162** | **冻结测试 3**：严格未见临床指标（6 项）与专科药物（6 种） |
| `robustness` | **126** | **冻结测试 4**：高斯/运动模糊、随机手指遮挡、局部反光、大角度旋转、阴影退化拒识 |
| `cross_modal_conflict` | **159** | **冻结测试 5**：7 类图文临床矛盾（高危值/血压/血糖/体温/检验单/药盒/过敏/慢病） |
| `general_vqa` | **108** | **冻结测试 6**：通用单据表格与柱状图 VQA（防灾难性遗忘对照） |

---

## 3. Phase 4–6 训练、困难样本挖掘与六维评测矩阵（GPU 实验状态：Pending）

> **声明**：Phase 4–6 脚本与单元测试已全部完成并离线验证（`--dry-run` / `mock_oracle` / `pytest` 9/9 通过），实验室 RTX 4090 上的真实模型训练与评测尚未启动，下表指标均严格标注为 `Pending`。

| 实验组 | 配置摘要 | JSON 合规率 | 字段 F1 | OCR CER | 数值准确率 | 图文冲突 Macro-F1 | 低质量 FAR / FRR | 通用 VQA 保持 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A. Base 原始模型 | Qwen2.5-VL-7B-Instruct | Pending | Pending | Pending | Pending | Pending | Pending | Pending | `Pending` |
| B. Base + 优化 Prompt | Qwen2.5-VL-7B + 解耦 Prompt | Pending | Pending | Pending | Pending | Pending | Pending | Pending | `Pending` |
| C. QLoRA Rank 8 | 4-bit NF4, `r=8`, `freeze_vit=true` | Pending | Pending | Pending | Pending | Pending | Pending | Pending | `Pending` |
| D. QLoRA Rank 16 | 4-bit NF4, `r=16`, `freeze_vit=true` | Pending | Pending | Pending | Pending | Pending | Pending | Pending | `Pending` |
| E. QLoRA + 困难样本闭环 | Round 2 (Dev Badcase Mining) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | `Pending` |
| F. QLoRA + 通用混合训练 | Medical + General Doc Mix | Pending | Pending | Pending | Pending | Pending | Pending | Pending | `Pending` |

### 实验室 RTX 4090 / 魔搭 24GB GPU 复现命令（就绪）
> 魔搭 PAI-DSW（`/mnt/workspace/MedVision-Align` 独立目录隔离）一键安装与运行指南见 [docs/MODELSCOPE_RUNBOOK.md](docs/MODELSCOPE_RUNBOOK.md)，3,600 条真实 DINOv2 去重人工抽查与零泄漏审计原文归档见 [docs/reports/full_3600/](docs/reports/full_3600/)。

```bash
# 0. 批量推理（支持 vLLM OpenAI-compatible 并发或本地 HF+PEFT）
python scripts/run_vlm_infer.py --data-dir data/full_3600 --model qwen25-vl-base --prompt-variant decoupled_v1 --out-jsonl outputs/B_base_prompt/test_preds.jsonl

# 1. Phase 4: 生成运行清单并检查命令（--dry-run 不启动训练；去掉 --dry-run 在 GPU 上执行）
python scripts/run_train_qlora.py --exp D_qlora_r16 --data-dir data/full_3600 --dry-run

# 2. Phase 5: 仅基于 Dev 预测自动归类 7 类 Bad Case 并合成 Round-2 训练数据（硬拒绝任何冻结测试集）
python scripts/run_hard_mining.py --data-dir data/full_3600 --dev-preds outputs/D_qlora_r16/dev_preds.jsonl

# 3. Phase 6: 六维冻结测试集双轨评测（分别输出 vlm_native 与 vlm_plus_guard）
python scripts/run_eval.py --data-dir data/full_3600 --pred-file outputs/D_qlora_r16/test_preds.jsonl --out-json outputs/D_qlora_r16/eval_report.json
```

---

## 4. 目录结构

```text
MedVision-Align/
├── configs/
│   ├── data_pipeline.yaml                # 质量阈值、DINOv2/CLIP 去重与 OOD Holdout 配置
│   ├── datasets_registry.yaml            # 数据源、许可证、PII 与再分发合规登记表
│   ├── schema/medical_doc_v1.schema.json # Draft 2020-12 结构化医疗文档 Schema
│   └── train/exp_matrix.yaml             # Phase 4 实验组 A-F 配置矩阵
├── src/medvision_align/
│   ├── data/                             # 增强、14 版式渲染、质量诊断、内容感知去重、校验、分组划分
│   ├── train/experiment_logger.py        # ms-swift 命令构建与实验复现清单记录器
│   ├── mining/hard_example_miner.py      # Phase 5 Dev 专用 7 类 Badcase 归类与 Round-2 合成
│   └── eval/
│       ├── leakage_audit.py              # 6 项硬零泄漏审计门禁
│       ├── deterministic_guard.py        # 确定性临床安全规则层（用于双轨归因分离）
│       └── metrics.py                    # Schema/Field F1/CER/NumAcc/ANLS/Macro-F1/FAR/FRR/P50/P95
├── scripts/
│   ├── run_data_pipeline.py
│   ├── run_dedup_audit.py                # 真实 DINOv2 vs HOG 去重对照与人工抽查报告
│   ├── run_leakage_audit.py
│   ├── run_train_qlora.py
│   ├── run_hard_mining.py
│   └── run_eval.py
└── tests/
    ├── test_data_pipeline.py
    └── test_eval_and_mining.py
```

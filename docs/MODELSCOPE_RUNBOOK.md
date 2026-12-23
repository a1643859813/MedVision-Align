# 魔搭社区（ModelScope PAI-DSW 24GB GPU）复现指南

> **目录隔离硬约束**：本项目所有代码、数据、模型权重与训练产出**全部严格放在 `/mnt/workspace/MedVision-Align/`**，绝不触碰 `/mnt/workspace/` 下其他已有目录（如灵码 / Ling 项目）。

---

## 1. 启动实例与拉取代码

1. 在魔搭「我的 Notebook」选择 **NVIDIA GPU 环境（8核 32GB 显存24G，CUDA）** 并启动（单次最长运行 4 小时，持久化目录为 `/mnt/workspace`）。
2. 打开 Terminal，克隆到独立子目录：

```bash
cd /mnt/workspace
git clone https://github.com/a1643859813/MedVision-Align.git
cd /mnt/workspace/MedVision-Align
bash scripts/setup_modelscope.sh
```

---

## 2. 生成 3,600 条严格防泄漏数据集 + 内网拉取基座模型

```bash
cd /mnt/workspace/MedVision-Align

# 1) 生成 3,600 条全量数据（DINOv2 ViT-S/14 + 6 项零泄漏门禁，约 1.5~2 分钟）
python scripts/run_dedup_audit.py --samples 3600 --out-dir data/full_3600 --allow-hf-download
python scripts/run_leakage_audit.py --data-dir data/full_3600

# 2) 从魔搭内网高速下载 Qwen2.5-VL-7B-Instruct（约 2~5 分钟）
modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct \
  --local_dir /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct
```

---

## 3. 24GB 显存稳妥训练流程（核心闭环：B → D → Mining → E）

> **显存安全参数**：已默认配置 `--gradient_checkpointing true`、`--max_length 1536` 与 `MAX_PIXELS=401408`，24GB A10/4090 峰值显存稳压在 **16～18 GB**，避免 OOM。单组训练约 1.8～2.5 小时，可在单次 4 小时额度内跑完。

### Step A：实验组 B（Base + 优化 Prompt，无需训练）
```bash
# 方式 1：vLLM 服务 + 8 并发批量推理（推荐，1,463 条约 25~35 分钟）
vllm serve /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct \
  --served-model-name qwen25-vl-base --port 8000 --max-model-len 2048 --gpu-memory-utilization 0.85 &

python scripts/run_vlm_infer.py \
  --data-dir data/full_3600 \
  --model qwen25-vl-base \
  --prompt-variant decoupled_v1 \
  --concurrency 8 \
  --out-jsonl outputs/B_base_prompt/test_preds.jsonl

python scripts/run_eval.py \
  --data-dir data/full_3600 \
  --pred-file outputs/B_base_prompt/test_preds.jsonl \
  --out-json outputs/B_base_prompt/eval_report.json
```

### Step B：实验组 D（4-bit QLoRA Rank 16，后台防断连）
```bash
# 先 dry-run 核对命令，再去掉 --dry-run 后台执行
export MAX_PIXELS=401408
python scripts/run_train_qlora.py \
  --exp D_qlora_r16 \
  --data-dir data/full_3600 \
  --model-path /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct \
  --dry-run

nohup python scripts/run_train_qlora.py \
  --exp D_qlora_r16 \
  --data-dir data/full_3600 \
  --model-path /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct \
  > outputs/D_qlora_r16/train.log 2>&1 &
tail -f outputs/D_qlora_r16/train.log
```

### Step C：Phase 5 Dev 困难样本挖掘 → 实验组 E（Round-2 闭环）
```bash
# 1) 仅在 Dev 集（428 条）上跑推理（严禁使用冻结测试集！）
python scripts/run_vlm_infer.py \
  --data-dir data/full_3600 \
  --splits dev \
  --backend hf_local \
  --model /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct \
  --lora-path outputs/D_qlora_r16/checkpoint-best \
  --out-jsonl outputs/D_qlora_r16/dev_preds.jsonl

# 2) 自动归类 7 类 Badcase 并合成 Round-2 训练数据（不把 Dev 复制进 Train）
python scripts/run_hard_mining.py \
  --data-dir data/full_3600 \
  --dev-preds outputs/D_qlora_r16/dev_preds.jsonl \
  --out-dir outputs/hard_mining

# 3) 启动 Round-2 实验组 E
nohup python scripts/run_train_qlora.py \
  --exp E_qlora_hard_mining \
  --data-dir data/full_3600 \
  --model-path /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct \
  > outputs/E_qlora_hard_mining/train.log 2>&1 &
```

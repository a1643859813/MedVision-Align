# MedVision-Align 3600 样本 DINOv2 ViT-S/14 去重对照与人工抽查报告

## 1. DINOv2 ViT-S/14 vs `hog_fallback` 去重对照

| 维度 | DINOv2 ViT-S/14 + FAISS | `hog_fallback` + FAISS |
|---|---:|---:|
| 实际使用后端 | `dinov2_vits14 (facebook/dinov2-small, cuda)` | `hog_fallback` |
| 向量维度 | 384 | 144 |
| 耗时 (s) | 73.81 | 45.76 |
| 原始样本数 | 3600 | 3600 |
| 精确重复丢弃 | 0 | 0 |
| 语义+视觉近重复丢弃 | 375 | 375 |
| 同版式不同内容保留（条 / 对） | 3599 / 292284 | 3600 / 290624 |
| 去重后保留样本数 | **3225** | **3225** |
| 零泄漏审计门禁 | **PASS (6/6)** | — |

## 2. 误删风险抽查（已丢弃的近重复样本对）

- 在抽样的 120 对已归并重复对中，**摘要存在任何差异的对数**：**0**

### 2.1 摘要存在差异的已丢弃样本对（重点人工核查是否误删）

- 无（所有已丢弃重复对的临床摘要均完全一致）。

### 2.2 常规已丢弃重复对抽样（前 10 对）

| Pair | Task | Template | Exact | pHash | Cosine | ContentSim | Summary A |
|---|---|---|---|---:|---:|---:|---|
| `mv_lab_0069` / `mv_lab_0737` | `lab_report` | `lab_classic_green` | False | 0 | 1.0 | 1.0 | 甘油三酯 1.2mmol/L |
| `mv_lab_0072` / `mv_lab_0849` | `lab_report` | `lab_minimal_bw` | False | 6 | 0.9711 | 1.0 | 肌钙蛋白I 0.1ng/mL |
| `mv_lab_0090` / `mv_lab_0565` | `lab_report` | `lab_minimal_bw` | False | 2 | 0.9947 | 1.0 | 甘油三酯 1.4mmol/L |
| `mv_lab_0120` / `mv_lab_0246` | `lab_report` | `lab_minimal_bw` | False | 4 | 0.9851 | 1.0 | 白细胞 6.710^9/L |
| `mv_lab_0201` / `mv_lab_0265` | `lab_report` | `lab_hospital_blue` | False | 6 | 0.9928 | 1.0 | 糖化血红蛋白 4.8% |
| `mv_lab_0247` / `mv_lab_0257` | `lab_report` | `lab_minimal_bw` | False | 4 | 0.9787 | 1.0 | 肌钙蛋白I 0.1ng/mL |
| `mv_lab_0247` / `mv_lab_0303` | `lab_report` | `lab_minimal_bw` | False | 4 | 0.995 | 1.0 | 肌钙蛋白I 0.1ng/mL |
| `mv_lab_0247` / `mv_lab_0435` | `lab_report` | `lab_minimal_bw` | False | 4 | 0.9892 | 1.0 | 肌钙蛋白I 0.1ng/mL |
| `mv_lab_0247` / `mv_lab_0464` | `lab_report` | `lab_minimal_bw` | False | 6 | 0.9788 | 1.0 | 肌钙蛋白I 0.1ng/mL |
| `mv_lab_0257` / `mv_lab_0303` | `lab_report` | `lab_hospital_blue` | False | 6 | 0.9713 | 1.0 | 肌钙蛋白I 0.1ng/mL |

## 3. 漏删风险抽查（高视觉相似度 + 中高内容相似度 `0.55 <= content_sim < 0.85` 保留样本对）

- 共检出 **80** 对边界保留样本（按 `content_sim` 降序排列，展示前 15 对供人工确认是否漏删）：

| Pair | Task | Template | pHash | Cosine | ContentSim | Summary A | Summary B |
|---|---|---|---:|---:|---:|---|---|
| `mv_lab_0005` / `mv_lab_0445` | `lab_report` | `lab_classic_green` | 6 | 0.982 | 0.6923 | 尿素氮 2.7mmol/L；总胆固醇 2.9mmol/L | 尿素氮 2.7mmol/L |
| `mv_lab_0010` / `mv_lab_0023` | `lab_report` | `lab_minimal_bw` | 2 | 0.9991 | 0.6667 | C反应蛋白 9.2mg/L | C反应蛋白 2.1mg/L |
| `mv_lab_0010` / `mv_lab_0721` | `lab_report` | `lab_minimal_bw` | 2 | 0.9989 | 0.6667 | C反应蛋白 9.2mg/L | C反应蛋白 6.1mg/L |
| `mv_lab_0010` / `mv_lab_0331` | `lab_report` | `lab_minimal_bw` | 2 | 0.9987 | 0.6667 | C反应蛋白 9.2mg/L | C反应蛋白 1.8mg/L |
| `mv_lab_0010` / `mv_lab_0359` | `lab_report` | `lab_minimal_bw` | 0 | 0.9986 | 0.6667 | C反应蛋白 9.2mg/L | C反应蛋白 0.8mg/L |
| `mv_lab_0016` / `mv_lab_0302` | `lab_report` | `lab_classic_green` | 0 | 0.9986 | 0.6667 | 游离T4 21.2pmol/L | 游离T4 19.8pmol/L |
| `mv_lab_0011` / `mv_lab_0130` | `lab_report` | `lab_hospital_blue` | 4 | 0.9965 | 0.6667 | 游离T4 30.6pmol/L | 游离T4 13.7pmol/L |
| `mv_lab_0011` / `mv_lab_0789` | `lab_report` | `lab_hospital_blue` | 2 | 0.9938 | 0.6667 | 游离T4 30.6pmol/L | 游离T4 29.6pmol/L |
| `mv_lab_0016` / `mv_lab_0537` | `lab_report` | `lab_classic_green` | 2 | 0.9929 | 0.6667 | 游离T4 21.2pmol/L | 游离T4 26.2pmol/L |
| `mv_lab_0016` / `mv_lab_0336` | `lab_report` | `lab_classic_green` | 2 | 0.9927 | 0.6667 | 游离T4 21.2pmol/L | 游离T4 27.6pmol/L |
| `mv_lab_0011` / `mv_lab_0333` | `lab_report` | `lab_hospital_blue` | 0 | 0.9926 | 0.6667 | 游离T4 30.6pmol/L | 游离T4 10.4pmol/L |
| `mv_lab_0011` / `mv_lab_0086` | `lab_report` | `lab_hospital_blue` | 0 | 0.9924 | 0.6667 | 游离T4 30.6pmol/L | 游离T4 29.4pmol/L |
| `mv_lab_0008` / `mv_lab_0284` | `lab_report` | `lab_minimal_bw` | 2 | 0.992 | 0.6667 | 游离T4 25.9pmol/L | 游离T4 19.3pmol/L |
| `mv_lab_0016` / `mv_lab_0097` | `lab_report` | `lab_classic_green` | 6 | 0.9884 | 0.6667 | 游离T4 21.2pmol/L | 游离T4 25.1pmol/L |
| `mv_lab_0016` / `mv_lab_0240` | `lab_report` | `lab_classic_green` | 2 | 0.9846 | 0.6667 | 游离T4 21.2pmol/L | 游离T4 21.3pmol/L |

## 4. `same_template_diff_content` 保护抽样（视觉高度相似 `cosine >= 0.96` 但内容不同 -> 安全保留）

| Pair | Template | pHash | DINOv2 Cosine | ContentSim | Summary A | Summary B |
|---|---|---:|---:|---:|---|---|
| `mv_lab_0001` / `mv_lab_0004` | `lab_minimal_bw` | 6 | 0.9717 | 0.3846 | 总胆固醇 0.9mmol/L | 低密度脂蛋白 1.3mmol/L |
| `mv_lab_0001` / `mv_lab_0008` | `lab_minimal_bw` | 6 | 0.9819 | 0.3571 | 总胆固醇 0.9mmol/L | 游离T4 25.9pmol/L |
| `mv_lab_0001` / `mv_lab_0011` | `lab_minimal_bw` | 6 | 0.9749 | 0.3571 | 总胆固醇 0.9mmol/L | 游离T4 30.6pmol/L |
| `mv_lab_0001` / `mv_lab_0012` | `lab_minimal_bw` | 6 | 0.9724 | 0.3846 | 总胆固醇 0.9mmol/L | 血肌酐 111.8umol/L |
| `mv_lab_0001` / `mv_lab_0016` | `lab_minimal_bw` | 6 | 0.9802 | 0.3571 | 总胆固醇 0.9mmol/L | 游离T4 21.2pmol/L |
| `mv_lab_0001` / `mv_lab_0017` | `lab_minimal_bw` | 6 | 0.98 | 0.3846 | 总胆固醇 0.9mmol/L | 总胆红素 3.0umol/L |
| `mv_lab_0001` / `mv_lab_0027` | `lab_minimal_bw` | 6 | 0.9848 | 0.3571 | 总胆固醇 0.9mmol/L | 血钾 6.82mmol/L |
| `mv_lab_0001` / `mv_lab_0031` | `lab_minimal_bw` | 2 | 0.9882 | 0.3846 | 总胆固醇 0.9mmol/L | 尿素氮 7.3mmol/L |
| `mv_lab_0001` / `mv_lab_0045` | `lab_minimal_bw` | 6 | 0.9768 | 0.3571 | 总胆固醇 0.9mmol/L | 白细胞 8.710^9/L |
| `mv_lab_0001` / `mv_lab_0047` | `lab_minimal_bw` | 4 | 0.9796 | 0.3846 | 总胆固醇 0.9mmol/L | 尿素氮 6.7mmol/L |

## 5. 按任务分布的去重留存统计（DINOv2）

| Task | Raw | Kept | Dropped | Drop Rate |
|---|---:|---:|---:|---:|
| `cross_modal_conflict` | 504 | 453 | 51 | 10.1% |
| `device_reading` | 447 | 357 | 90 | 20.1% |
| `general_vqa` | 216 | 216 | 0 | 0.0% |
| `lab_report` | 1078 | 1061 | 17 | 1.6% |
| `low_quality_reject` | 360 | 360 | 0 | 0.0% |
| `medication_box` | 779 | 591 | 188 | 24.1% |
| `unit_value_anomaly` | 216 | 187 | 29 | 13.4% |

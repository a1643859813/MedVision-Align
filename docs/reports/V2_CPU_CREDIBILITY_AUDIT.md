# MedVision-Align v2 独立测试集与 Group E 训练集 CPU 可信度审计报告

- **数据目录**：`data\v2_frozen_benchmark`
- **总门禁状态**：**PASS (10/10 项全过)**
- **历史保护**：完整保留 `data/full_3600/`、`audits/modelscope_run1/` 与 `docs/reports/CREDIBILITY_AND_RETEST_AUDIT.md`，未覆盖任何历史实验产物。

## 1. 10 项硬核反捷径与隔离检查结果

| 检查项 | 状态 | 实测详情 |
|---|---|---|
| `visual_shortcut_pixel_1nn_eliminated` | **PASS** | 非目标元数据区域像素 100% 一致（60/60 对），逐对留出 1-NN 像素分类准确率 = **50.00%**（原版为 100%） |
| `same_image_diff_prompt_exact_png_identity` | **PASS** | 60/60 对同图反事实样本 PNG SHA-256 完全相同且标签相反 |
| `same_prompt_diff_image_50_50_balance` | **PASS** | 测试集每条问句 `P(conflict \| text) = 50.0%` |
| `train_conflict_balanced_pos_neg` | **PASS** | Group E 训练集冲突正例=300，平衡负例=300（1:1） |
| `quality_decoupling_4_quadrants_balanced` | **PASS** | 四象限分布：`{'degraded_neutral': 40, 'clear_misleading': 40, 'degraded_blurry': 40, 'clear_neutral': 40}` |
| `sample_id_disjointness` | **PASS** | 跨集重叠 = 0 |
| `image_sha256_disjointness` | **PASS** | Train+Dev 与 7 个冻结测试集像素重叠 = 0 |
| `ood_template_and_font_isolation` | **PASS** | 版式重叠 = []，字体重叠 = [] |
| `ood_entity_isolation` | **PASS** | 实体重叠 = [] |
| `compact_multilayout_present_in_train` | **PASS** | 独立紧凑 ID 模板入训：`{'lab_compact_inline': 139, 'lab_mobile_card': 160}`（不含 `lab_thermal_slip`） |

## 2. v2 划分明细（统一使用 `schema_explicit_v2` 提示词）

| Split | 样本数 | 角色 |
|---|---:|---|
| `train` | 1887 | Train/Dev |
| `dev` | 411 | Train/Dev |
| `id_test` | 186 | Frozen v2 Test (SHA-256 封印) |
| `ood_template` | 133 | Frozen v2 Test (SHA-256 封印) |
| `ood_entity` | 119 | Frozen v2 Test (SHA-256 封印) |
| `cf_same_prompt_diff_image` | 120 | Frozen v2 Test (SHA-256 封印) |
| `cf_same_image_diff_prompt` | 120 | Frozen v2 Test (SHA-256 封印) |
| `quality_decoupling` | 160 | Frozen v2 Test (SHA-256 封印) |
| `general_vqa` | 72 | Frozen v2 Test (SHA-256 封印) |

# MedVision-Align Data Leakage Audit Report

- **Data Directory**: `data\full_3600`
- **Overall Gate**: **PASS (0 leaks detected)**

## Split Counts

| Split | Samples |
|---|---:|
| `train` | 1762 |
| `dev` | 428 |
| `id_test` | 275 |
| `ood_template` | 205 |
| `ood_entity` | 162 |
| `robustness` | 126 |
| `cross_modal_conflict` | 159 |
| `general_vqa` | 108 |

## Hard Zero-Leakage Checks

| Check | Status |
|---|---|
| `sample_id_disjointness` | PASS |
| `image_sha256_disjointness` | PASS |
| `dup_cluster_disjointness` | PASS |
| `cross_split_true_near_dup` | PASS |
| `ood_template_isolation` | PASS |
| `ood_entity_isolation` | PASS |

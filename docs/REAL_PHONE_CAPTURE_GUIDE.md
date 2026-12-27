# 独立手机实拍测试集采集与标注指南（0 PII 合规规范）

> **目的**：检验 `Base / Group D / Group E` 在真实手机拍摄光照、纸张纹理、镜头透视畸变与真实印刷排版下的泛化能力（永不进入训练集）。

## 1. 隐私与合规红线（0 PII）
- **严禁拍摄任何真实患者检验单、处方或含个人姓名/身份证/手机号/住院号/条形码/二维码的图片**。
- 推荐拍摄 **30～60 张** 以下 4 类安全素材：
  1. **脱敏打印模拟化验单**（10～15 张）：把合成或自编假数据的检验单打印到 A4 纸/热敏纸，在桌面/自然光/台灯下斜拍、带轻微阴影或折痕；
  2. **常见药盒外包装**（10～15 张）：实拍家中常备药盒正面/侧面（药名、规格、警示语），避免拍到药房贴的个人姓名贴；
  3. **家用血压计 / 体温计 / 血糖仪屏幕**（10～15 张）：实拍 LCD/OLED 屏幕读数（含轻微反光、不同拍摄角度）；
  4. **低质量实拍拒识样本**（5～10 张）：故意手抖失焦、强反光或手指遮挡关键数值，配中性问句（不提示“拍糊了”）。

## 2. 目录放置与 Schema 校验命令
1. 将实拍图片（`.jpg` / `.png`）放入 `data/real_phone_test/images/`；
2. 按 `configs/schema/medical_doc_v1.schema.json` 填写 `data/real_phone_test/splits/real_phone_test.jsonl`；
3. 运行 Schema 校验与防泄漏核验：
   ```bash
   python -c "import json; from pathlib import Path; from medvision_align.data.schema_validator import validate_dataset; recs=[json.loads(l) for l in Path('data/real_phone_test/splits/real_phone_test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]; print(validate_dataset(recs))"
   ```
4. 统一提示词三方推理：
   ```bash
   python scripts/run_vlm_infer.py --data-dir data/real_phone_test --splits real_phone_test --model qwen25-vl-e --prompt-variant schema_explicit_v2 --out-jsonl outputs/v2_generalization/group_e_real_phone.jsonl
   ```

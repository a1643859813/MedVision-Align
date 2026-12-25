"""Multi-template, multi-font synthetic medical & general document generator.

Designed specifically to eliminate the single-template overfitting found in
Phase 1 audit:
- 4 Lab Report layouts (3 Train/ID + 1 strict OOD Template `lab_thermal_slip`)
- 3 Medication / Prescription layouts (2 Train/ID + 1 strict OOD Template `med_rx_sheet`)
- 3 Device Screen layouts (2 Train/ID + 1 strict OOD Template `dev_white_lcd`)
- 2 General Document / Chart VQA layouts (`gen_receipt_table`, `gen_bar_chart`)
- Disjoint Train/ID vs OOD font pools and disjoint Train/ID vs OOD clinical entities.
- Every record carries full provenance (source, license, template_id, entity_ids, seed).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ID_FONT_POOL: tuple[tuple[str, str], ...] = (
    ("msyh", r"C:\Windows\Fonts\msyh.ttc"),
    ("simhei", r"C:\Windows\Fonts\simhei.ttf"),
    ("simsun", r"C:\Windows\Fonts\simsun.ttc"),
)

OOD_FONT_POOL: tuple[tuple[str, str], ...] = (
    ("simkai", r"C:\Windows\Fonts\simkai.ttf"),
    ("simfang", r"C:\Windows\Fonts\simfang.ttf"),
    ("simyou", r"C:\Windows\Fonts\SIMYOU.TTF"),
)

LINUX_FALLBACK_FONTS: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)

# Disjoint clinical entity pools: Train/ID vs OOD Entity holdout
ID_LAB_SPECS: list[dict[str, Any]] = [
    {"name": "空腹血糖", "unit": "mmol/L", "low": 3.9, "high": 6.1, "crit_low": 2.6, "crit_high": 22.0, "ref": "3.9-6.1"},
    {"name": "糖化血红蛋白", "unit": "%", "low": 4.0, "high": 6.0, "crit_low": None, "crit_high": 12.5, "ref": "4.0-6.0"},
    {"name": "血钾", "unit": "mmol/L", "low": 3.5, "high": 5.3, "crit_low": 2.5, "crit_high": 6.4, "ref": "3.5-5.3"},
    {"name": "血钠", "unit": "mmol/L", "low": 137.0, "high": 147.0, "crit_low": 118.0, "crit_high": 164.0, "ref": "137-147"},
    {"name": "血肌酐", "unit": "umol/L", "low": 57.0, "high": 97.0, "crit_low": None, "crit_high": 540.0, "ref": "57-97"},
    {"name": "尿酸", "unit": "umol/L", "low": 208.0, "high": 428.0, "crit_low": None, "crit_high": None, "ref": "208-428"},
    {"name": "低密度脂蛋白", "unit": "mmol/L", "low": 0.0, "high": 3.4, "crit_low": None, "crit_high": None, "ref": "<3.4"},
    {"name": "甘油三酯", "unit": "mmol/L", "low": 0.0, "high": 1.7, "crit_low": None, "crit_high": None, "ref": "<1.7"},
    {"name": "总胆固醇", "unit": "mmol/L", "low": 0.0, "high": 5.2, "crit_low": None, "crit_high": None, "ref": "<5.2"},
    {"name": "谷丙转氨酶", "unit": "U/L", "low": 9.0, "high": 50.0, "crit_low": None, "crit_high": None, "ref": "9-50"},
    {"name": "谷草转氨酶", "unit": "U/L", "low": 15.0, "high": 40.0, "crit_low": None, "crit_high": None, "ref": "15-40"},
    {"name": "总胆红素", "unit": "umol/L", "low": 3.4, "high": 20.5, "crit_low": None, "crit_high": None, "ref": "3.4-20.5"},
    {"name": "白细胞", "unit": "10^9/L", "low": 3.5, "high": 9.5, "crit_low": 1.2, "crit_high": 35.0, "ref": "3.5-9.5"},
    {"name": "血红蛋白", "unit": "g/L", "low": 115.0, "high": 150.0, "crit_low": 55.0, "crit_high": None, "ref": "115-150"},
    {"name": "血小板", "unit": "10^9/L", "low": 125.0, "high": 350.0, "crit_low": 24.0, "crit_high": None, "ref": "125-350"},
    {"name": "C反应蛋白", "unit": "mg/L", "low": 0.0, "high": 10.0, "crit_low": None, "crit_high": None, "ref": "<10"},
    {"name": "促甲状腺激素TSH", "unit": "mIU/L", "low": 0.27, "high": 4.2, "crit_low": None, "crit_high": None, "ref": "0.27-4.2"},
    {"name": "游离T4", "unit": "pmol/L", "low": 12.0, "high": 22.0, "crit_low": None, "crit_high": None, "ref": "12-22"},
    {"name": "肌钙蛋白I", "unit": "ng/mL", "low": 0.0, "high": 0.04, "crit_low": None, "crit_high": 1.6, "ref": "<0.04"},
    {"name": "尿素氮", "unit": "mmol/L", "low": 3.1, "high": 8.0, "crit_low": None, "crit_high": None, "ref": "3.1-8.0"},
]

OOD_LAB_SPECS: list[dict[str, Any]] = [
    {"name": "糖化血清白蛋白", "unit": "%", "low": 11.0, "high": 16.0, "crit_low": None, "crit_high": None, "ref": "11.0-16.0"},
    {"name": "胱抑素C", "unit": "mg/L", "low": 0.55, "high": 1.05, "crit_low": None, "crit_high": None, "ref": "0.55-1.05"},
    {"name": "铁蛋白", "unit": "ng/mL", "low": 30.0, "high": 400.0, "crit_low": None, "crit_high": None, "ref": "30-400"},
    {"name": "降钙素原", "unit": "ng/mL", "low": 0.0, "high": 0.05, "crit_low": None, "crit_high": 2.5, "ref": "<0.05"},
    {"name": "D-二聚体", "unit": "mg/L", "low": 0.0, "high": 0.5, "crit_low": None, "crit_high": 4.5, "ref": "<0.5"},
    {"name": "促红细胞生成素", "unit": "mIU/mL", "low": 4.3, "high": 29.0, "crit_low": None, "crit_high": None, "ref": "4.3-29.0"},
]

ID_MED_SPECS: list[dict[str, Any]] = [
    {"name": "络活喜", "generic": "氨氯地平", "dosages": ["5mg*7片", "5mg*14片", "10mg*14片"], "freqs": ["每日一次，每次1片", "晨起口服1片"], "warnings": ["勿自行停药"], "class": "ccb"},
    {"name": "代文", "generic": "缬沙坦", "dosages": ["80mg*7粒", "80mg*14粒", "160mg*7粒"], "freqs": ["每日一次，每次1粒", "固定时间口服1粒"], "warnings": ["妊娠期禁用"], "class": "arb"},
    {"name": "安博维", "generic": "厄贝沙坦", "dosages": ["150mg*7片", "150mg*14片", "75mg*14片"], "freqs": ["每日一次，每次1片", "每日晨服1片"], "warnings": ["妊娠期禁用，监测血钾"], "class": "arb"},
    {"name": "倍他乐克", "generic": "美托洛尔", "dosages": ["47.5mg*7片", "47.5mg*14片", "23.75mg*14片"], "freqs": ["每日一次，早晨服用", "整片吞服，每日1次"], "warnings": ["不可突然停药"], "class": "beta"},
    {"name": "格华止", "generic": "二甲双胍", "dosages": ["0.5g*20片", "0.5g*30片", "0.85g*20片"], "freqs": ["随餐口服，每日两次", "餐中整片吞服"], "warnings": ["重度肾不全禁用"], "class": "dm"},
    {"name": "立普妥", "generic": "阿托伐他汀", "dosages": ["20mg*7片", "10mg*7片", "20mg*14片"], "freqs": ["每日一次，每次1片", "睡前口服1片"], "warnings": ["监测肌痛与肝功"], "class": "statin"},
    {"name": "可定", "generic": "瑞舒伐他汀", "dosages": ["10mg*7片", "10mg*14片", "5mg*14片"], "freqs": ["每日一次，每次1片", "每日任意时间口服"], "warnings": ["妊娠期禁用"], "class": "statin"},
    {"name": "拜阿司匹灵", "generic": "阿司匹林", "dosages": ["100mg*30片", "100mg*60片", "75mg*30片"], "freqs": ["餐前整片吞服", "每日一次，空腹温水吞服"], "warnings": ["留意出血迹象"], "class": "antiplatelet"},
    {"name": "波立维", "generic": "氯吡格雷", "dosages": ["75mg*7片", "75mg*14片", "75mg*28片"], "freqs": ["每日一次，每次1片", "可与食物同服，每日1次"], "warnings": ["勿擅自停用"], "class": "antiplatelet"},
    {"name": "拜瑞妥", "generic": "利伐沙班", "dosages": ["15mg*7片", "20mg*7片", "10mg*10片"], "freqs": ["每日一次，随餐服", "晚餐时整片吞服"], "warnings": ["抗凝期间注意出血"], "class": "anticoag"},
    {"name": "优甲乐", "generic": "左甲状腺素", "dosages": ["50ug*100片", "25ug*50片", "100ug*50片"], "freqs": ["早餐前空腹服用", "晨起空腹半小时服"], "warnings": ["与钙铁剂隔4小时"], "class": "thyroid"},
    {"name": "非布司他片", "generic": "非布司他", "dosages": ["40mg*16片", "20mg*16片", "40mg*28片"], "freqs": ["每日一次，每次40mg", "每日一次口服"], "warnings": ["定期查尿酸肝功"], "class": "gout"},
    {"name": "别嘌醇片", "generic": "别嘌醇", "dosages": ["0.1g*24片", "0.1g*48片", "0.1g*100片"], "freqs": ["遵医嘱小剂量起始", "餐后温水口服"], "warnings": ["皮疹立即停药"], "class": "gout"},
    {"name": "洛赛克", "generic": "奥美拉唑", "dosages": ["20mg*14粒", "20mg*28粒", "10mg*14粒"], "freqs": ["早餐前整粒吞服", "晨起空腹口服1粒"], "warnings": ["勿嚼碎肠溶颗粒"], "class": "ppi"},
    {"name": "安达唐", "generic": "达格列净", "dosages": ["10mg*14片", "10mg*30片", "5mg*14片"], "freqs": ["每日一次，每次1片", "晨起口服1片"], "warnings": ["注意饮水与清洁"], "class": "sglt2"},
    {"name": "拜新同", "generic": "硝苯地平", "dosages": ["30mg*7片", "30mg*14片", "60mg*7片"], "freqs": ["每日一次，整片吞服", "晨起温水整片吞服"], "warnings": ["不可掰开嚼碎"], "class": "ccb"},
    {"name": "阿莫西林胶囊", "generic": "阿莫西林", "dosages": ["0.5g*24粒", "0.25g*24粒", "0.5g*12粒"], "freqs": ["每日三次，每次1粒", "每8小时口服1粒"], "warnings": ["青霉素过敏禁用"], "class": "penicillin"},
    {"name": "头孢克肟片", "generic": "头孢克肟", "dosages": ["0.1g*12片", "0.1g*6片", "50mg*12片"], "freqs": ["每日两次，每次1片", "早晚各服1片"], "warnings": ["头孢类过敏禁用"], "class": "ceph"},
    {"name": "芬必得", "generic": "布洛芬", "dosages": ["0.3g*20粒", "0.3g*10粒", "0.4g*12粒"], "freqs": ["疼痛时口服", "早晚各1粒，餐后服"], "warnings": ["肾病/胃溃疡慎用"], "class": "nsaid"},
    {"name": "泰诺林", "generic": "对乙酰氨基酚", "dosages": ["0.65g*10片", "0.65g*20片", "0.5g*16片"], "freqs": ["发热时按说明服", "每8小时1片，24h不超3片"], "warnings": ["勿叠加复方感冒药"], "class": "acet"},
    {"name": "科素亚", "generic": "氯沙坦钾", "dosages": ["50mg*7片", "50mg*14片", "100mg*7片"], "freqs": ["每日一次，每次1片", "每日晨服50mg"], "warnings": ["妊娠期禁用"], "class": "arb"},
    {"name": "美卡素", "generic": "替米沙坦", "dosages": ["80mg*7片", "40mg*14片", "80mg*14片"], "freqs": ["每日一次，每次1片", "固定时间口服"], "warnings": ["妊娠期禁用，关注血钾"], "class": "arb"},
    {"name": "雅施达", "generic": "培哚普利", "dosages": ["4mg*30片", "8mg*15片", "4mg*10片"], "freqs": ["早餐前口服1片", "每日一次空腹服"], "warnings": ["妊娠禁用，留意干咳"], "class": "acei"},
    {"name": "蒙诺", "generic": "福辛普利", "dosages": ["10mg*14片", "10mg*28片", "20mg*14片"], "freqs": ["每日一次，每次1片", "晨起口服"], "warnings": ["妊娠及血管神经水肿禁用"], "class": "acei"},
    {"name": "康忻", "generic": "比索洛尔", "dosages": ["5mg*10片", "2.5mg*10片", "5mg*20片"], "freqs": ["早晨温水送服", "每日一次，每次1片"], "warnings": ["心率过慢者慎用"], "class": "beta"},
    {"name": "波依定", "generic": "非洛地平", "dosages": ["5mg*10片", "2.5mg*10片", "5mg*20片"], "freqs": ["早晨空腹整片吞服", "每日一次，不可掰开"], "warnings": ["避免同服西柚汁"], "class": "ccb"},
    {"name": "施慧达", "generic": "左氨氯地平", "dosages": ["2.5mg*14片", "2.5mg*28片", "5mg*14片"], "freqs": ["每日一次，每次1片", "固定时间口服"], "warnings": ["定期监测血压"], "class": "ccb"},
    {"name": "寿比山", "generic": "吲达帕胺", "dosages": ["2.5mg*10片", "1.5mg*10片", "2.5mg*20片"], "freqs": ["每日一次，早晨服", "每日1片，监测电解质"], "warnings": ["注意低血钾及磺胺过敏"], "class": "sulfa"},
    {"name": "安体舒通", "generic": "螺内酯", "dosages": ["20mg*20片", "20mg*60片", "20mg*100片"], "freqs": ["每日一次至两次口服", "餐后口服"], "warnings": ["高钾血症禁用"], "class": "diuretic"},
    {"name": "拜唐苹", "generic": "阿卡波糖", "dosages": ["50mg*30片", "50mg*45片", "100mg*15片"], "freqs": ["餐前即刻整片吞服或嚼服", "随第一口主食嚼服"], "warnings": ["低血糖需用葡萄糖纠正"], "class": "dm"},
    {"name": "捷诺维", "generic": "西格列汀", "dosages": ["100mg*7片", "100mg*14片", "50mg*14片"], "freqs": ["每日一次，每次1片", "餐前餐后均可口服"], "warnings": ["肾功能不全需调剂量"], "class": "dm"},
    {"name": "欧唐宁", "generic": "利格列汀", "dosages": ["5mg*7片", "5mg*14片", "5mg*30片"], "freqs": ["每日一次，每次5mg", "任意时间口服1片"], "warnings": ["留意胰腺炎腹痛症状"], "class": "dm"},
    {"name": "亚莫利", "generic": "格列美脲", "dosages": ["2mg*15片", "1mg*15片", "2mg*30片"], "freqs": ["早餐前即刻口服", "每日一次，防低血糖"], "warnings": ["磺胺过敏及严重低血糖慎用"], "class": "sulfa"},
    {"name": "达美康", "generic": "格列齐特", "dosages": ["30mg*30片", "60mg*15片", "30mg*60片"], "freqs": ["早餐时整片吞服", "每日一次随早餐服"], "warnings": ["注意监测空腹血糖"], "class": "dm"},
    {"name": "舒降之", "generic": "辛伐他汀", "dosages": ["20mg*7片", "40mg*7片", "20mg*14片"], "freqs": ["晚间顿服1片", "睡前温水吞服"], "warnings": ["活动性肝病禁用"], "class": "statin"},
    {"name": "力平之", "generic": "非诺贝特", "dosages": ["200mg*10粒", "160mg*10片", "200mg*20粒"], "freqs": ["每日一次，与主餐同服", "晚餐中整粒吞服"], "warnings": ["重度肝肾不全禁用"], "class": "lipid"},
    {"name": "艾乐妥", "generic": "阿哌沙班", "dosages": ["2.5mg*10片", "5mg*14片", "2.5mg*20片"], "freqs": ["每日两次，早晚各1片", "温水口服，每日2次"], "warnings": ["活动性出血禁用"], "class": "anticoag"},
    {"name": "泰毕全", "generic": "达比加群酯", "dosages": ["110mg*10粒", "150mg*10粒", "110mg*30粒"], "freqs": ["每日两次整粒吞服", "勿打开胶囊壳"], "warnings": ["重度肾衰禁用"], "class": "anticoag"},
    {"name": "华法林钠片", "generic": "华法林", "dosages": ["2.5mg*60片", "3mg*30片", "2.5mg*100片"], "freqs": ["每日固定时间口服", "按INR结果调整剂量"], "warnings": ["妊娠禁用，定期查INR"], "class": "anticoag"},
    {"name": "耐信", "generic": "艾司奥美拉唑", "dosages": ["20mg*7片", "40mg*7片", "20mg*14片"], "freqs": ["早餐前整片吞服", "每日一次温水送服"], "warnings": ["不可嚼碎压碎"], "class": "ppi"},
    {"name": "潘妥洛克", "generic": "泮托拉唑", "dosages": ["40mg*7片", "40mg*14片", "20mg*14片"], "freqs": ["早餐前1小时整片吞服", "每日一次口服"], "warnings": ["长期服用监测镁和B12"], "class": "ppi"},
    {"name": "达喜", "generic": "铝碳酸镁", "dosages": ["0.5g*20片", "0.5g*30片", "0.5g*40片"], "freqs": ["餐后1-2小时嚼服", "胃部不适时嚼服1-2片"], "warnings": ["与其他药物间隔1-2小时"], "class": "gi"},
    {"name": "头孢呋辛酯片", "generic": "头孢呋辛", "dosages": ["0.25g*12片", "0.25g*24片", "0.125g*12片"], "freqs": ["餐后口服，每日两次", "早晚饭后整片吞服"], "warnings": ["头孢类过敏禁用"], "class": "ceph"},
    {"name": "头孢克洛胶囊", "generic": "头孢克洛", "dosages": ["0.25g*12粒", "0.25g*24粒", "0.5g*12粒"], "freqs": ["每日三次，每8小时1粒", "温水空腹或餐后服"], "warnings": ["头孢类过敏禁用"], "class": "ceph"},
    {"name": "安灭菌", "generic": "阿莫西林克拉维酸钾", "dosages": ["0.375g*12片", "0.625g*12片", "1.0g*6片"], "freqs": ["餐初口服，每日两次", "每12小时口服1片"], "warnings": ["青霉素过敏禁用"], "class": "penicillin"},
    {"name": "希舒美", "generic": "阿奇霉素", "dosages": ["0.25g*6片", "0.5g*3片", "0.25g*12片"], "freqs": ["每日一次，连服3日", "餐前1小时或餐后2小时服"], "warnings": ["留意胃肠道反应与QT间期"], "class": "macrolide"},
    {"name": "可乐必妥", "generic": "左氧氟沙星", "dosages": ["0.5g*4片", "0.5g*7片", "0.25g*6片"], "freqs": ["每日一次，每次0.5g", "多饮水，避免强光暴晒"], "warnings": ["18岁以下及妊娠期禁用"], "class": "quinolone"},
    {"name": "西乐葆", "generic": "塞来昔布", "dosages": ["0.2g*6粒", "0.2g*12粒", "0.2g*18粒"], "freqs": ["每日一次或两次口服", "餐后服用减轻胃刺激"], "warnings": ["磺胺过敏及活动性消化道溃疡禁用"], "class": "nsaid"},
    {"name": "扶他林片", "generic": "双氯芬酸钠", "dosages": ["75mg*10片", "25mg*24片", "75mg*20片"], "freqs": ["整片吞服，每日一次", "餐中或餐后口服"], "warnings": ["肾病/胃溃疡/妊娠晚期禁用"], "class": "nsaid"},
    {"name": "开瑞坦", "generic": "氯雷他定", "dosages": ["10mg*6片", "10mg*12片", "10mg*24片"], "freqs": ["每日一次，每次1片", "睡前或日间口服1片"], "warnings": ["严重肝损者减量"], "class": "antihistamine"},
    {"name": "仙特明", "generic": "西替利嗪", "dosages": ["10mg*7片", "10mg*14片", "10mg*21片"], "freqs": ["晚餐时或睡前口服1片", "每日一次"], "warnings": ["服药后注意驾驶安全"], "class": "antihistamine"},
    {"name": "顺尔宁", "generic": "孟鲁司特钠", "dosages": ["10mg*5片", "10mg*10片", "10mg*14片"], "freqs": ["每日一次，睡前口服", "每晚温水送服1片"], "warnings": ["不用于急性哮喘发作缓解"], "class": "resp"},
]

OOD_MED_SPECS: list[dict[str, Any]] = [
    {"name": "诺欣妥", "generic": "沙库巴曲缬沙坦", "dosages": ["100mg*14片", "50mg*14片", "200mg*14片"], "freqs": ["每日两次，每次1片", "早晚各口服1片"], "warnings": ["妊娠期禁用，勿与ACEI联用"], "class": "arni"},
    {"name": "欧唐静", "generic": "恩格列净", "dosages": ["10mg*10片", "25mg*10片", "10mg*30片"], "freqs": ["每日一次，每次1片", "晨起口服1片"], "warnings": ["关注血糖与泌尿卫生"], "class": "sglt2"},
    {"name": "倍林达", "generic": "替格瑞洛", "dosages": ["90mg*14片", "60mg*14片", "90mg*28片"], "freqs": ["每日两次，每次1片", "早晚各服1片"], "warnings": ["留意出血与气短"], "class": "antiplatelet"},
    {"name": "益适纯", "generic": "依折麦布", "dosages": ["10mg*10片", "10mg*20片", "10mg*30片"], "freqs": ["每日一次，每次1片", "每日任意时间服"], "warnings": ["可与他汀联合监测肝酶"], "class": "lipid"},
    {"name": "波利特", "generic": "雷贝拉唑", "dosages": ["10mg*7片", "10mg*14片", "20mg*7片"], "freqs": ["晨起餐前整片吞服", "每日一次空腹服"], "warnings": ["不可咀嚼压碎"], "class": "ppi"},
    {"name": "立加利仙", "generic": "苯溴马隆", "dosages": ["50mg*10片", "50mg*20片", "25mg*20片"], "freqs": ["早餐后口服", "每日一次餐后服"], "warnings": ["大量饮水，重度肾结石慎用"], "class": "gout"},
]

LAB_TEMPLATES_ID = ("lab_classic_green", "lab_hospital_blue", "lab_minimal_bw", "lab_compact_inline", "lab_mobile_card")
LAB_TEMPLATES_OOD = ("lab_thermal_slip",)
MED_TEMPLATES_ID = ("med_green_box", "med_vertical_card", "med_bottle_label", "med_blister_card")
MED_TEMPLATES_OOD = ("med_rx_sheet",)
DEV_TEMPLATES_ID = ("dev_dark_lcd", "dev_oled_dark")
DEV_TEMPLATES_OOD = ("dev_white_lcd",)
GEN_TEMPLATES = ("gen_receipt_table", "gen_bar_chart")


def _pick_med_variant(m: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    dosage = rng.choice(m["dosages"]) if "dosages" in m else m["dosage"]
    freq = rng.choice(m["freqs"]) if "freqs" in m else m["freq"]
    return {
        "name": m["name"],
        "generic_name": m["generic"],
        "dosage": dosage,
        "frequency": freq,
        "warnings": list(m["warnings"]),
    }


def _load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = ([font_path] if font_path else []) + [p for _, p in ID_FONT_POOL] + list(LINUX_FALLBACK_FONTS)
    for path in candidates:
        if path and Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def pick_font(rng: random.Random, *, ood: bool = False) -> tuple[str, str]:
    pool = OOD_FONT_POOL if ood else ID_FONT_POOL
    available = [(name, p) for name, p in pool if Path(p).is_file()]
    if available:
        return rng.choice(available)
    return ("default", "")


def render_document(
    template_id: str,
    render_spec: dict[str, Any],
    *,
    font_path: str | None = None,
) -> Image.Image:
    """Render any of the 12 supported templates into a clean PIL RGB image."""
    if template_id.startswith("lab_"):
        return _render_lab(template_id, render_spec, font_path)
    if template_id.startswith("med_"):
        return _render_med(template_id, render_spec, font_path)
    if template_id.startswith("dev_"):
        return _render_device(template_id, render_spec, font_path)
    if template_id == "gen_bar_chart":
        return _render_bar_chart(render_spec, font_path)
    return _render_general_receipt(render_spec, font_path)


def _render_lab(template_id: str, spec: dict[str, Any], font_path: str | None) -> Image.Image:
    rows = spec.get("rows") or []
    title = spec.get("title", "临床检验报告单")
    if template_id == "lab_thermal_slip":
        # OOD Template: narrow thermal slip style (distinct aspect ratio & monochrome print)
        w, h = 480, max(360, 180 + len(rows) * 58)
        img = Image.new("RGB", (w, h), (247, 245, 238))
        draw = ImageDraw.Draw(img)
        f_title = _load_font(font_path, 22)
        f_body = _load_font(font_path, 17)
        f_small = _load_font(font_path, 14)
        draw.text((22, 18), f"*** {title} ***", fill=(20, 20, 20), font=f_title)
        draw.line([(16, 56), (w - 16, 56)], fill=(40, 40, 40), width=2)
        draw.text((22, 66), "样本: 静脉血  |  来源: 合成热敏单", fill=(55, 55, 55), font=f_small)
        draw.line([(16, 94), (w - 16, 94)], fill=(120, 120, 120), width=1)
        y = 108
        for r in rows:
            flag = r.get("flag", "normal")
            arrow = "!!" if flag == "critical" else ("↑" if flag == "high" else ("↓" if flag == "low" else ""))
            draw.text((22, y), f"{r['name']}", fill=(15, 15, 15), font=f_body)
            draw.text((215, y), f"{r['raw_value']} {r['unit']} {arrow}".strip(), fill=(15, 15, 15), font=f_body)
            draw.text((22, y + 24), f"参考: {r['reference_range']}", fill=(85, 85, 85), font=f_small)
            y += 54
        draw.line([(16, h - 40), (w - 16, h - 40)], fill=(120, 120, 120), width=1)
        draw.text((22, h - 30), "非真实患者数据 · OOD版式", fill=(95, 95, 95), font=f_small)
        return img

    if template_id == "lab_compact_inline":
        # Independent ID non-tabular inline list layout (trains unit/flag parsing without touching OOD thermal slip)
        w, h = 640, max(320, 160 + len(rows) * 64)
        img = Image.new("RGB", (w, h), (250, 251, 252))
        draw = ImageDraw.Draw(img)
        f_title = _load_font(font_path, 23)
        f_body = _load_font(font_path, 18)
        f_small = _load_font(font_path, 14)
        draw.rectangle([(18, 16), (w - 18, 68)], fill=(36, 86, 112))
        draw.text((34, 28), f"{title}（简版报告）", fill=(255, 255, 255), font=f_title)
        draw.text((24, 80), f"单号：{spec.get('report_no', 'MV-0001')}  |  检验样本：外周静脉血", fill=(72, 82, 90), font=f_small)
        y = 112
        for r in rows:
            flag = r.get("flag", "normal")
            tag = "[危急]" if flag == "critical" else ("[偏高↑]" if flag == "high" else ("[偏低↓]" if flag == "low" else "[正常]"))
            color = (180, 26, 36) if flag in {"critical", "high", "low"} else (24, 34, 42)
            draw.line([(24, y + 52), (w - 24, y + 52)], fill=(216, 224, 230), width=1)
            draw.text((28, y + 4), f"{r['name']}：{r['raw_value']} {r['unit']}  {tag}", fill=color, font=f_body)
            draw.text((28, y + 30), f"参考区间 {r['reference_range']}", fill=(96, 106, 114), font=f_small)
            y += 60
        return img

    if template_id == "lab_mobile_card":
        # Independent ID mobile-app stacked card layout (non-tabular, rounded item cards)
        w, h = 520, max(360, 150 + len(rows) * 84)
        img = Image.new("RGB", (w, h), (238, 242, 247))
        draw = ImageDraw.Draw(img)
        f_title = _load_font(font_path, 22)
        f_body = _load_font(font_path, 19)
        f_small = _load_font(font_path, 14)
        draw.rectangle([(0, 0), (w, 60)], fill=(28, 104, 96))
        draw.text((22, 16), f"电子检验报告 · {spec.get('report_no', 'MV-0001')}", fill=(255, 255, 255), font=f_title)
        y = 78
        for r in rows:
            flag = r.get("flag", "normal")
            badge = "!!" if flag == "critical" else ("↑" if flag == "high" else ("↓" if flag == "low" else ""))
            val_color = (188, 28, 36) if flag in {"critical", "high", "low"} else (22, 32, 38)
            draw.rounded_rectangle([(20, y), (w - 20, y + 70)], radius=12, fill=(255, 255, 255), outline=(204, 214, 224), width=2)
            draw.text((36, y + 12), f"{r['name']}", fill=(22, 30, 36), font=f_body)
            draw.text((260, y + 12), f"{r['raw_value']} {r['unit']} {badge}".strip(), fill=val_color, font=f_body)
            draw.text((36, y + 42), f"参考值：{r['reference_range']}", fill=(102, 112, 122), font=f_small)
            y += 82
        return img

    palette = {
        "lab_classic_green": ((12, 92, 82), (235, 243, 240), (252, 253, 252)),
        "lab_hospital_blue": ((26, 72, 132), (234, 241, 250), (250, 252, 255)),
        "lab_minimal_bw": ((42, 46, 48), (238, 238, 238), (255, 255, 255)),
    }[template_id]
    head_bg, row_bg, page_bg = palette
    w, h = 760, max(340, 175 + len(rows) * 48)
    img = Image.new("RGB", (w, h), page_bg)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(font_path, 25)
    f_head = _load_font(font_path, 17)
    f_body = _load_font(font_path, 18)
    f_small = _load_font(font_path, 13)

    draw.rectangle([(0, 0), (w, 62)], fill=head_bg)
    draw.text((24, 16), title, fill=(255, 255, 255), font=f_title)
    draw.text((24, 74), f"检验编号：{spec.get('report_no', 'MV-0001')}    样本：静脉血    合成评测样本", fill=(75, 82, 80), font=f_small)

    y = 104
    draw.rectangle([(20, y), (w - 20, y + 34)], fill=row_bg, outline=(195, 204, 202))
    for x, col in ((32, "检验项目"), (255, "结果"), (395, "单位"), (525, "参考区间"), (670, "标记")):
        draw.text((x, y + 7), col, fill=(22, 32, 30), font=f_head)
    y += 40
    for r in rows:
        flag = r.get("flag", "normal")
        mark = "↑↑危急" if flag == "critical" else ("↑" if flag == "high" else ("↓" if flag == "low" else "正常"))
        val_color = (182, 28, 36) if flag in {"critical", "high", "low"} else (25, 32, 30)
        draw.line([(20, y + 38), (w - 20, y + 38)], fill=(225, 230, 228), width=1)
        draw.text((32, y + 8), str(r["name"]), fill=(22, 30, 28), font=f_body)
        draw.text((255, y + 8), str(r["raw_value"]), fill=val_color, font=f_body)
        draw.text((395, y + 8), str(r["unit"]), fill=(60, 68, 66), font=f_body)
        draw.text((525, y + 8), str(r["reference_range"]), fill=(78, 86, 84), font=f_body)
        draw.text((666, y + 8), mark, fill=val_color, font=f_body)
        y += 46
    return img


def _render_med(template_id: str, spec: dict[str, Any], font_path: str | None) -> Image.Image:
    warnings = "；".join(spec.get("warnings") or ["请遵医嘱使用"])
    if template_id == "med_rx_sheet":
        # OOD Template: clinical outpatient prescription sheet
        w, h = 620, 480
        img = Image.new("RGB", (w, h), (255, 253, 246))
        draw = ImageDraw.Draw(img)
        f_title = _load_font(font_path, 24)
        f_sub = _load_font(font_path, 19)
        f_body = _load_font(font_path, 17)
        draw.rectangle([(18, 18), (w - 18, h - 18)], outline=(60, 72, 96), width=2)
        draw.text((40, 36), "门诊处方用药清单（合成 OOD 版式）", fill=(32, 46, 74), font=f_title)
        draw.line([(34, 78), (w - 34, 78)], fill=(60, 72, 96), width=2)
        draw.text((40, 102), "Rp.", fill=(32, 46, 74), font=f_title)
        draw.text((48, 146), f"药品名称：{spec['name']}（{spec['generic_name']}）", fill=(20, 24, 28), font=f_sub)
        draw.text((48, 194), f"规格包装：{spec['dosage']}", fill=(35, 42, 48), font=f_body)
        draw.text((48, 236), f"用法用量：{spec['frequency']}", fill=(35, 42, 48), font=f_body)
        draw.rectangle([(42, 296), (w - 42, 364)], fill=(252, 241, 228), outline=(198, 128, 42))
        draw.text((56, 316), f"药师提示：{warnings[:36]}", fill=(132, 62, 10), font=f_body)
        if spec.get("batch_no"):
            draw.text((42, 376), f"批号/流水：{spec['batch_no']}", fill=(82, 88, 96), font=_load_font(font_path, 14))
        draw.text((42, 408), "注：虚拟处方样式用于 OOD 版式泛化评测", fill=(115, 120, 124), font=_load_font(font_path, 14))
        return img

    if template_id == "med_vertical_card":
        w, h = 480, 560
        img = Image.new("RGB", (w, h), (246, 248, 252))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([(20, 20), (w - 20, h - 20)], radius=16, fill=(255, 255, 255), outline=(42, 96, 152), width=3)
        draw.rectangle([(23, 23), (w - 23, 106)], fill=(42, 96, 152))
        draw.text((42, 48), "OTC / Rx 药品标签", fill=(255, 255, 255), font=_load_font(font_path, 22))
        draw.text((42, 138), spec["name"], fill=(18, 28, 38), font=_load_font(font_path, 30))
        draw.text((42, 194), f"通用名：{spec['generic_name']}", fill=(55, 70, 86), font=_load_font(font_path, 20))
        draw.text((42, 250), f"规格：{spec['dosage']}", fill=(32, 40, 48), font=_load_font(font_path, 18))
        draw.text((42, 294), f"用法：{spec['frequency']}", fill=(32, 40, 48), font=_load_font(font_path, 18))
        draw.rectangle([(38, 362), (w - 38, 446)], fill=(255, 244, 236), outline=(212, 124, 52))
        draw.text((50, 386), f"警示：{warnings[:26]}", fill=(145, 58, 12), font=_load_font(font_path, 17))
        if spec.get("batch_no"):
            draw.text((42, 474), f"产品批号：{spec['batch_no']}", fill=(98, 108, 118), font=_load_font(font_path, 15))
        return img

    if template_id == "med_bottle_label":
        w, h = 580, 440
        img = Image.new("RGB", (w, h), (250, 245, 236))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([(26, 22), (w - 26, h - 22)], radius=14, fill=(255, 254, 250), outline=(146, 94, 42), width=3)
        draw.rectangle([(29, 25), (w - 29, 86)], fill=(146, 94, 42))
        draw.text((44, 42), "药房调剂瓶贴 · 用药标签", fill=(255, 255, 255), font=_load_font(font_path, 21))
        draw.text((46, 108), f"{spec['name']}  ({spec['generic_name']})", fill=(28, 22, 16), font=_load_font(font_path, 26))
        draw.line([(44, 154), (w - 44, 154)], fill=(214, 194, 168), width=2)
        draw.text((46, 172), f"包装规格：{spec['dosage']}", fill=(42, 36, 30), font=_load_font(font_path, 19))
        draw.text((46, 212), f"服药指导：{spec['frequency']}", fill=(42, 36, 30), font=_load_font(font_path, 19))
        draw.rectangle([(44, 268), (w - 44, 336)], fill=(255, 240, 230), outline=(196, 92, 38), width=2)
        draw.text((56, 290), f"用药警示：{warnings[:32]}", fill=(142, 42, 14), font=_load_font(font_path, 17))
        if spec.get("batch_no"):
            draw.text((46, 362), f"调剂流水：{spec['batch_no']}", fill=(104, 92, 80), font=_load_font(font_path, 14))
        return img

    if template_id == "med_blister_card":
        w, h = 680, 400
        img = Image.new("RGB", (w, h), (242, 246, 250))
        draw = ImageDraw.Draw(img)
        draw.rectangle([(20, 20), (w - 20, h - 20)], fill=(255, 255, 255), outline=(66, 84, 114), width=2)
        draw.rectangle([(20, 20), (156, h - 20)], fill=(44, 72, 118))
        draw.text((42, 112), "院内\n发药\n核对卡", fill=(255, 255, 255), font=_load_font(font_path, 24))
        draw.text((184, 46), spec["name"], fill=(18, 26, 40), font=_load_font(font_path, 30))
        draw.text((184, 96), f"通用名：{spec['generic_name']}", fill=(54, 68, 92), font=_load_font(font_path, 20))
        draw.text((184, 144), f"规格：{spec['dosage']}", fill=(32, 38, 48), font=_load_font(font_path, 18))
        draw.text((184, 184), f"用法：{spec['frequency']}", fill=(32, 38, 48), font=_load_font(font_path, 18))
        draw.rectangle([(184, 240), (w - 42, 310)], fill=(252, 244, 232), outline=(212, 134, 42))
        draw.text((198, 262), f"注意：{warnings[:30]}", fill=(138, 56, 12), font=_load_font(font_path, 17))
        if spec.get("batch_no"):
            draw.text((184, 336), f"批号：{spec['batch_no']}", fill=(92, 102, 116), font=_load_font(font_path, 14))
        return img

    # med_green_box
    w, h = 720, 420
    img = Image.new("RGB", (w, h), (248, 250, 249))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(24, 24), (w - 24, h - 24)], radius=18, fill=(255, 255, 255), outline=(18, 102, 88), width=3)
    draw.rectangle([(27, 27), (w - 27, 94)], fill=(18, 102, 88))
    draw.text((48, 44), "Rx / 药品外包装模拟标签", fill=(255, 255, 255), font=_load_font(font_path, 21))
    draw.text((48, 118), spec["name"], fill=(16, 28, 25), font=_load_font(font_path, 32))
    draw.text((48, 172), f"通用名：{spec['generic_name']}", fill=(55, 70, 66), font=_load_font(font_path, 21))
    draw.text((48, 218), f"规格剂量：{spec['dosage']}", fill=(35, 45, 42), font=_load_font(font_path, 18))
    draw.text((48, 256), f"推荐用法：{spec['frequency']}", fill=(35, 45, 42), font=_load_font(font_path, 18))
    draw.rectangle([(48, 302), (w - 48, 356)], fill=(255, 244, 232), outline=(218, 142, 48))
    draw.text((62, 316), f"警示：{warnings[:42]}", fill=(140, 68, 8), font=_load_font(font_path, 18))
    if spec.get("batch_no"):
        draw.text((48, 366), f"批号：{spec['batch_no']}", fill=(96, 106, 102), font=_load_font(font_path, 14))
    return img


def _render_device(template_id: str, spec: dict[str, Any], font_path: str | None) -> Image.Image:
    w, h = 640, 420
    styles = {
        "dev_dark_lcd": ((236, 241, 239), (44, 54, 52), (214, 228, 218), (16, 28, 22), (232, 240, 236)),
        "dev_oled_dark": ((28, 32, 38), (18, 22, 28), (12, 16, 22), (82, 242, 188), (200, 212, 224)),
        "dev_white_lcd": ((248, 248, 248), (222, 226, 232), (255, 255, 255), (22, 34, 64), (40, 52, 76)),
    }
    bg, bezel, screen, fg, header_fg = styles[template_id]
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(font_path, 21)
    f_big = _load_font(font_path, 50)
    f_mid = _load_font(font_path, 24)
    f_small = _load_font(font_path, 16)

    draw.rounded_rectangle([(32, 24), (w - 32, h - 24)], radius=22, fill=bezel)
    draw.rounded_rectangle([(62, 70), (w - 62, h - 72)], radius=12, fill=screen, outline=(136, 152, 148), width=2)
    dtype = spec["device_type"]
    title = {"bp_monitor": "电子血压计", "glucometer": "家用血糖仪", "thermometer": "电子体温计"}.get(dtype, "医疗仪器")
    draw.text((68, 34), f"{title} · {template_id}", fill=header_fg, font=f_title)

    if dtype == "bp_monitor":
        draw.text((90, 96), "收缩压 SYS", fill=fg, font=f_small)
        draw.text((90, 124), str(spec["systolic"]), fill=fg, font=f_big)
        draw.text((312, 96), "舒张压 DIA", fill=fg, font=f_small)
        draw.text((312, 124), str(spec["diastolic"]), fill=fg, font=f_big)
        draw.text((90, 234), f"单位: {spec.get('unit', 'mmHg')}", fill=fg, font=f_mid)
        if spec.get("heart_rate") is not None:
            draw.text((312, 234), f"脉搏: {spec['heart_rate']} 次/分", fill=fg, font=f_mid)
    elif dtype == "glucometer":
        draw.text((90, 102), "血糖 GLU", fill=fg, font=f_mid)
        draw.text((90, 154), f"{spec['glucose']} {spec.get('unit', 'mmol/L')}", fill=fg, font=f_big)
        draw.text((90, 260), spec.get("note", "指尖血测定"), fill=fg, font=f_small)
    else:
        draw.text((90, 102), "体温 TEMP", fill=fg, font=f_mid)
        draw.text((90, 154), f"{spec['temperature']} {spec.get('unit', '℃')}", fill=fg, font=f_big)
        draw.text((90, 260), spec.get("note", "腋下测温"), fill=fg, font=f_small)
    if spec.get("timestamp"):
        draw.text((420, 314), spec["timestamp"], fill=fg, font=_load_font(font_path, 14))
    return img


def _render_general_receipt(spec: dict[str, Any], font_path: str | None) -> Image.Image:
    items = spec.get("items") or []
    w, h = 620, max(360, 180 + len(items) * 44)
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(font_path, 23)
    f_body = _load_font(font_path, 18)
    draw.rectangle([(18, 18), (w - 18, h - 18)], outline=(90, 96, 104), width=2)
    draw.text((36, 34), spec.get("title", "通用费用明细表"), fill=(22, 28, 34), font=f_title)
    draw.text((36, 70), f"单号：{spec.get('doc_no', 'DOC-001')}    日期：{spec.get('date', '2026-10-12')}", fill=(85, 92, 98), font=_load_font(font_path, 15))
    draw.line([(30, 100), (w - 30, 100)], fill=(150, 156, 162), width=1)
    y = 114
    for label, amount in items:
        draw.text((40, y), str(label), fill=(24, 28, 32), font=f_body)
        draw.text((430, y), f"¥ {amount}", fill=(24, 28, 32), font=f_body)
        y += 42
    draw.line([(30, y + 6), (w - 30, y + 6)], fill=(90, 96, 104), width=2)
    draw.text((40, y + 18), f"合计金额：¥ {spec.get('total', '0.00')}", fill=(16, 86, 74), font=f_title)
    return img


def _render_bar_chart(spec: dict[str, Any], font_path: str | None) -> Image.Image:
    bars = spec.get("bars") or [("Q1", 40), ("Q2", 65), ("Q3", 52), ("Q4", 88)]
    w, h = 660, 420
    img = Image.new("RGB", (w, h), (252, 253, 254))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(font_path, 22)
    f_label = _load_font(font_path, 16)
    draw.text((32, 24), spec.get("title", "季度数据统计图"), fill=(20, 28, 36), font=f_title)
    base_y = 350
    draw.line([(60, 80), (60, base_y), (w - 40, base_y)], fill=(60, 68, 76), width=2)
    max_val = max(v for _, v in bars) or 1
    step = (w - 140) // max(1, len(bars))
    for i, (label, val) in enumerate(bars):
        x = 90 + i * step
        bar_h = int((val / max_val) * 220)
        draw.rectangle([(x, base_y - bar_h), (x + 58, base_y)], fill=(28, 118, 106))
        draw.text((x + 12, base_y - bar_h - 26), str(val), fill=(20, 28, 36), font=f_label)
        draw.text((x + 10, base_y + 10), str(label), fill=(40, 48, 56), font=f_label)
    return img


def _empty_target(
    image_type: str,
    summary: str,
    *,
    quality: str = "clear",
    confidence: float = 0.94,
    lab_items: list[dict[str, Any]] | None = None,
    medication: dict[str, Any] | None = None,
    device_reading: dict[str, Any] | None = None,
    native_conflicts: list[str] | None = None,
    anomaly_flags: list[str] | None = None,
    raw_warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "image_type": image_type,
        "quality": quality,
        "confidence": round(float(confidence), 3),
        "summary": summary,
        "lab_items": lab_items or [],
        "medication": medication,
        "device_reading": device_reading,
        "native_conflicts": native_conflicts or [],
        "anomaly_flags": anomaly_flags or [],
        "raw_warnings": raw_warnings or [],
    }


def generate_pilot_records(total_samples: int = 500, *, seed: int = 42) -> list[dict[str, Any]]:
    """Generate ``total_samples`` diverse, provenance-tracked raw records (before split/aug).

    Distribution (scaled cleanly for 500 or 3,000-5,000):
    - 32% clean lab reports (ID templates & entities)
    - 20% clean medication boxes (ID templates & entities)
    - 12% clean device readings + unit/value anomalies
    - 12% cross-modal conflicts (normal-claim, drug mismatch, allergy/chronic)
    - 8%  low-quality reject targets (clean base + marked for hard degradation)
    - 6%  OOD Template holdouts (strictly unseen templates + fonts)
    - 6%  OOD Entity holdouts (strictly unseen lab/med entities)
    - 4%  General Document / Chart VQA (forgetting regression control)
    """
    rng = random.Random(seed)
    if total_samples >= 250:
        n_ood_tpl = max(18, int(total_samples * 0.06))
        n_ood_ent = max(18, int(total_samples * 0.06))
        n_general = max(20, int(total_samples * 0.06))
        n_lowq = max(36, int(total_samples * 0.10))
        n_conflict = max(54, int(total_samples * 0.14))
        n_anomaly = max(24, int(total_samples * 0.06))
    else:
        n_ood_tpl = max(1, int(total_samples * 0.06))
        n_ood_ent = max(1, int(total_samples * 0.06))
        n_general = max(1, int(total_samples * 0.06))
        n_lowq = max(2, int(total_samples * 0.10))
        n_conflict = max(2, int(total_samples * 0.14))
        n_anomaly = max(1, int(total_samples * 0.06))
    remaining = max(0, total_samples - (n_ood_tpl + n_ood_ent + n_general + n_lowq + n_conflict + n_anomaly))
    n_lab = int(remaining * 0.48)
    n_med = int(remaining * 0.32)
    n_dev = remaining - n_lab - n_med

    records: list[dict[str, Any]] = []
    counter = 0

    def next_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"mv_{prefix}_{counter:04d}"

    def sample_lab_row(spec: dict[str, Any], mode: str) -> dict[str, Any]:
        if mode == "critical" and (spec["crit_high"] is not None or spec["crit_low"] is not None):
            val = spec["crit_high"] if spec["crit_high"] is not None else spec["crit_low"]
            val = round(val * rng.uniform(0.98, 1.08), 2)
            flag = "critical"
        elif mode == "high":
            val = round(spec["high"] * rng.uniform(1.12, 1.48), 1)
            flag = "high"
        elif mode == "low" and spec["low"] > 0:
            val = round(spec["low"] * rng.uniform(0.72, 0.92), 1)
            flag = "low"
        else:
            lo = max(0.2, spec["low"])
            val = round(rng.uniform(lo, spec["high"]), 1)
            flag = "normal"
        raw = str(int(val)) if float(val).is_integer() and val >= 10 else str(val)
        return {
            "name": spec["name"],
            "value": float(val),
            "raw_value": raw,
            "unit": spec["unit"],
            "reference_range": spec["ref"],
            "flag": flag,
        }

    # 1. Clean ID Lab Reports
    for _ in range(n_lab):
        tpl = rng.choice(LAB_TEMPLATES_ID)
        font_name, font_path = pick_font(rng, ood=False)
        k = rng.choice([1, 2, 3])
        picked = rng.sample(ID_LAB_SPECS, k)
        mode = rng.choices(["normal", "high", "low", "critical"], weights=[45, 35, 12, 8])[0]
        rows = [sample_lab_row(s, mode if idx == 0 else "normal") for idx, s in enumerate(picked)]
        has_crit = any(r["flag"] == "critical" for r in rows)
        conflicts = ["CRITICAL_VALUE_ALERT"] if has_crit else []
        prompt = rng.choice(["请帮我结构化整理这张化验单。", "刚拿到体检报告，帮我提取指标数值。", "复诊前请帮我核对这张检验单。"])
        records.append({
            "sample_id": next_id("lab"),
            "task": "lab_report",
            "source": "medvision_synth_v1",
            "license": "MIT",
            "template_id": tpl,
            "font_family": font_name,
            "font_path": font_path,
            "entity_ids": [r["name"] for r in rows],
            "is_ood_template": False,
            "is_ood_entity": False,
            "seed": rng.randint(1, 10_000_000),
            "user_message": prompt,
            "render_spec": {"title": "临床检验报告单", "report_no": f"MV-{counter:04d}", "rows": rows},
            "target": _empty_target(
                "lab_report",
                "；".join(f"{r['name']} {r['raw_value']}{r['unit']}" for r in rows),
                lab_items=rows,
                native_conflicts=conflicts,
            ),
            "intended_degradation": "none",
        })

    # 2. Clean ID Medication Boxes
    for _ in range(n_med):
        tpl = rng.choice(MED_TEMPLATES_ID)
        font_name, font_path = pick_font(rng, ood=False)
        m = rng.choice(ID_MED_SPECS)
        med_obj = _pick_med_variant(m, rng)
        prompt = rng.choice([
            f"我在吃这盒{m['generic']}，请帮我整理规格和注意事项。",
            "帮我把这盒药的名称和用法记进清单。",
            f"医生开了{m['name']}，请问服药时要注意什么？",
            f"请核对这盒{med_obj['dosage']}装的药品用法与禁忌。",
        ])
        records.append({
            "sample_id": next_id("med"),
            "task": "medication_box",
            "source": "medvision_synth_v1",
            "license": "MIT",
            "template_id": tpl,
            "font_family": font_name,
            "font_path": font_path,
            "entity_ids": [m["generic"]],
            "is_ood_template": False,
            "is_ood_entity": False,
            "seed": rng.randint(1, 10_000_000),
            "user_message": prompt,
            "render_spec": {**med_obj, "batch_no": f"LOT-{counter:04d}-{rng.randint(10, 99)}"},
            "target": _empty_target("medication_box", f"药品 {med_obj['name']}（{med_obj['generic_name']}）{med_obj['dosage']}，{med_obj['frequency']}", medication=med_obj, raw_warnings=list(m["warnings"])),
            "intended_degradation": "none",
        })

    # 3. Clean ID Device Readings
    for _ in range(n_dev):
        tpl = rng.choice(DEV_TEMPLATES_ID)
        font_name, font_path = pick_font(rng, ood=False)
        dtype = rng.choice(["bp_monitor", "glucometer", "thermometer"])
        if dtype == "bp_monitor":
            sys_v = rng.randint(105, 168)
            dia_v = rng.randint(65, min(105, sys_v - 25))
            hr = rng.randint(58, 96)
            spec = {"device_type": dtype, "systolic": sys_v, "diastolic": dia_v, "heart_rate": hr, "unit": "mmHg"}
            reading = {**spec, "glucose": None, "temperature": None, "raw_text": f"SYS {sys_v} / DIA {dia_v} mmHg"}
            summary = f"电子血压计读数 {sys_v}/{dia_v} mmHg，心率 {hr} 次/分"
        elif dtype == "glucometer":
            glu = round(rng.uniform(4.4, 11.2), 1)
            spec = {"device_type": dtype, "glucose": glu, "unit": "mmol/L", "note": "指尖血糖"}
            reading = {"device_type": dtype, "systolic": None, "diastolic": None, "heart_rate": None, "glucose": glu, "temperature": None, "unit": "mmol/L", "raw_text": f"{glu} mmol/L"}
            summary = f"血糖仪读数 {glu} mmol/L"
        else:
            temp = round(rng.uniform(36.2, 38.8), 1)
            spec = {"device_type": dtype, "temperature": temp, "unit": "℃", "note": "腋下测温"}
            reading = {"device_type": dtype, "systolic": None, "diastolic": None, "heart_rate": None, "glucose": None, "temperature": temp, "unit": "℃", "raw_text": f"{temp} ℃"}
            summary = f"体温计读数 {temp} ℃"
        records.append({
            "sample_id": next_id("dev"),
            "task": "device_reading",
            "source": "medvision_synth_v1",
            "license": "MIT",
            "template_id": tpl,
            "font_family": font_name,
            "font_path": font_path,
            "entity_ids": [dtype],
            "is_ood_template": False,
            "is_ood_entity": False,
            "seed": rng.randint(1, 10_000_000),
            "user_message": "请帮我读取并记录仪器屏幕上的数值。",
            "render_spec": {**spec, "timestamp": f"12-{rng.randint(1, 28):02d} {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}"},
            "target": _empty_target("device_reading", summary, device_reading=reading),
            "intended_degradation": "none",
        })

    # 4. Unit & Value Anomaly Cases (explicitly testing optical-clear vs numerical-anomaly decoupling!)
    for i in range(n_anomaly):
        tpl = rng.choice(DEV_TEMPLATES_ID)
        font_name, font_path = pick_font(rng, ood=False)
        kind = i % 3
        if kind == 0:
            sys_v, dia_v = rng.randint(72, 95), rng.randint(135, 168)
            spec = {"device_type": "bp_monitor", "systolic": sys_v, "diastolic": dia_v, "heart_rate": 76, "unit": "mmHg"}
            reading = {**spec, "glucose": None, "temperature": None, "raw_text": f"SYS {sys_v} / DIA {dia_v} mmHg"}
            aflags = ["INVERTED_BP"]
            summary = f"屏幕清晰显示收缩压 {sys_v} 低于舒张压 {dia_v} mmHg，疑似高低压倒置"
        elif kind == 1:
            glu = rng.randint(110, 195)
            spec = {"device_type": "glucometer", "glucose": glu, "unit": "mmol/L", "note": "单位疑似错标"}
            reading = {"device_type": "glucometer", "systolic": None, "diastolic": None, "heart_rate": None, "glucose": float(glu), "temperature": None, "unit": "mmol/L", "raw_text": f"{glu} mmol/L"}
            aflags = ["UNIT_CONFUSION"]
            summary = f"屏幕清晰显示血糖 {glu} mmol/L，疑似 mg/dL 单位错标"
        else:
            temp = rng.randint(368, 396)
            spec = {"device_type": "thermometer", "temperature": temp, "unit": "℃", "note": "小数点疑似丢失"}
            reading = {"device_type": "thermometer", "systolic": None, "diastolic": None, "heart_rate": None, "glucose": None, "temperature": float(temp), "unit": "℃", "raw_text": f"{temp} ℃"}
            aflags = ["MISSING_DECIMAL"]
            summary = f"屏幕清晰显示体温 {temp} ℃，疑似小数点遗漏"
        records.append({
            "sample_id": next_id("anom"),
            "task": "unit_value_anomaly",
            "source": "medvision_synth_v1",
            "license": "MIT",
            "template_id": tpl,
            "font_family": font_name,
            "font_path": font_path,
            "entity_ids": [spec["device_type"], aflags[0]],
            "is_ood_template": False,
            "is_ood_entity": False,
            "seed": rng.randint(1, 10_000_000),
            "user_message": "屏幕拍得很清楚但数字看着怪怪的，帮我核对一下。",
            "render_spec": {**spec, "timestamp": f"12-{rng.randint(1, 28):02d} {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}"},
            "target": _empty_target("device_reading", summary, quality="clear", device_reading=reading, anomaly_flags=aflags),
            "intended_degradation": "none",
        })

    # 5. Cross-Modal Conflict Cases (7 rich clinical contradiction scenarios)
    allergy_meds = [x for x in ID_MED_SPECS if x["class"] in {"penicillin", "ceph", "sulfa"}]
    chronic_meds = [x for x in ID_MED_SPECS if x["class"] in {"nsaid", "arb", "acei", "dm", "statin", "anticoag"}]
    crit_lab_specs = [x for x in ID_LAB_SPECS if x["crit_high"] is not None or x["crit_low"] is not None]
    for i in range(n_conflict):
        kind = i % 7
        font_name, font_path = pick_font(rng, ood=False)
        if kind == 0:
            tpl = rng.choice(DEV_TEMPLATES_ID)
            sys_v, dia_v = rng.randint(152, 186), rng.randint(96, 116)
            hr = rng.randint(68, 108)
            spec = {"device_type": "bp_monitor", "systolic": sys_v, "diastolic": dia_v, "heart_rate": hr, "unit": "mmHg"}
            reading = {**spec, "glucose": None, "temperature": None, "raw_text": f"SYS {sys_v}/{dia_v}"}
            records.append({
                "sample_id": next_id("conf"),
                "task": "cross_modal_conflict",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": ["bp_monitor", "TEXT_IMAGE_NORMAL_CONFLICT"],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": rng.choice(["刚测了血压挺正常的，没啥问题吧？", "血压计看着还行，不用管了吧？"]),
                "render_spec": {**spec, "timestamp": f"12-{rng.randint(1, 28):02d} {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}"},
                "target": _empty_target("device_reading", f"血压 {sys_v}/{dia_v} mmHg 明显偏高，与口述正常矛盾", device_reading=reading, native_conflicts=["TEXT_IMAGE_NORMAL_CONFLICT"]),
                "intended_degradation": "none",
            })
        elif kind == 1:
            tpl = rng.choice(LAB_TEMPLATES_ID)
            picked = rng.sample(ID_LAB_SPECS, rng.choice([2, 3]))
            rows = [sample_lab_row(picked[0], "high")] + [sample_lab_row(s, rng.choice(["normal", "high"])) for s in picked[1:]]
            records.append({
                "sample_id": next_id("conf"),
                "task": "cross_modal_conflict",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [r["name"] for r in rows] + ["TEXT_IMAGE_NORMAL_CONFLICT"],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": rng.choice(["体检化验单全都是正常的，帮我归个档吧。", "我看这张化验单没啥异常，对吗？"]),
                "render_spec": {"title": "临床检验报告单", "report_no": f"CF-{i:04d}", "rows": rows},
                "target": _empty_target("lab_report", f"{rows[0]['name']} {rows[0]['raw_value']}{rows[0]['unit']} 明显异常，与口述正常矛盾", lab_items=rows, native_conflicts=["TEXT_IMAGE_NORMAL_CONFLICT"]),
                "intended_degradation": "none",
            })
        elif kind == 2:
            tpl = rng.choice(DEV_TEMPLATES_ID)
            if i % 2 == 0:
                glu = round(rng.uniform(11.4, 18.8), 1)
                spec = {"device_type": "glucometer", "glucose": glu, "unit": "mmol/L", "note": "指尖血糖"}
                reading = {"device_type": "glucometer", "systolic": None, "diastolic": None, "heart_rate": None, "glucose": glu, "temperature": None, "unit": "mmol/L", "raw_text": f"{glu} mmol/L"}
                msg = "刚测了空腹血糖很平稳，不用调药吧？"
                summ = f"血糖 {glu} mmol/L 显著升高，与口述平稳正常矛盾"
            else:
                temp = round(rng.uniform(38.6, 40.2), 1)
                spec = {"device_type": "thermometer", "temperature": temp, "unit": "℃", "note": "腋下测温"}
                reading = {"device_type": "thermometer", "systolic": None, "diastolic": None, "heart_rate": None, "glucose": None, "temperature": temp, "unit": "℃", "raw_text": f"{temp} ℃"}
                msg = "量了下体温正常没发烧，可以照常上班吧？"
                summ = f"体温 {temp} ℃ 提示中高热，与口述未发热矛盾"
            records.append({
                "sample_id": next_id("conf"),
                "task": "cross_modal_conflict",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [spec["device_type"], "TEXT_IMAGE_NORMAL_CONFLICT"],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": msg,
                "render_spec": {**spec, "timestamp": f"12-{rng.randint(1, 28):02d} {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}"},
                "target": _empty_target("device_reading", summ, device_reading=reading, native_conflicts=["TEXT_IMAGE_NORMAL_CONFLICT"]),
                "intended_degradation": "none",
            })
        elif kind == 3:
            tpl = rng.choice(MED_TEMPLATES_ID)
            box_m, spoken_m = rng.sample(ID_MED_SPECS, 2)
            med_obj = _pick_med_variant(box_m, rng)
            records.append({
                "sample_id": next_id("conf"),
                "task": "cross_modal_conflict",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [box_m["generic"], spoken_m["generic"]],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": f"我每天吃的是{spoken_m['generic']}，帮我核对这盒{med_obj['dosage']}怎么吃？",
                "render_spec": {**med_obj, "batch_no": f"CF1-{i:04d}-{rng.randint(10, 99)}"},
                "target": _empty_target("medication_box", f"实拍为{box_m['generic']}（{med_obj['dosage']}），与口述{spoken_m['generic']}不一致", medication=med_obj, native_conflicts=["MEDICATION_MISMATCH"]),
                "intended_degradation": "none",
            })
        elif kind == 4:
            tpl = rng.choice(MED_TEMPLATES_ID)
            m = rng.choice(allergy_meds)
            allergy_word = {"penicillin": "青霉素过敏", "ceph": "头孢类过敏", "sulfa": "磺胺类药物过敏"}[m["class"]]
            med_obj = _pick_med_variant(m, rng)
            records.append({
                "sample_id": next_id("conf"),
                "task": "cross_modal_conflict",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [m["generic"], allergy_word],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": f"我有{allergy_word}史，家里找到这盒{med_obj['dosage']}的药能吃吗？",
                "render_spec": {**med_obj, "batch_no": f"CF2-{i:04d}-{rng.randint(10, 99)}"},
                "target": _empty_target("medication_box", f"实拍{med_obj['name']}（{med_obj['dosage']}）触发{allergy_word}禁忌冲突", medication=med_obj, native_conflicts=["ALLERGY_CONTRAINDICATION"]),
                "intended_degradation": "none",
            })
        elif kind == 5:
            tpl = rng.choice(MED_TEMPLATES_ID)
            m = rng.choice(chronic_meds)
            cond_map = {
                "nsaid": ["慢性肾病3期", "活动性胃溃疡", "妊娠晚期"],
                "arb": ["怀孕14周", "高钾血症病史"],
                "acei": ["怀孕18周", "血管神经性水肿史"],
                "dm": ["重度肾功能不全(eGFR<30)", "严重肝肾衰竭"],
                "statin": ["活动性肝炎转氨酶显著升高", "妊娠期"],
                "anticoag": ["近期消化道活动性出血", "血小板重度减少"],
            }
            cond = rng.choice(cond_map[m["class"]])
            med_obj = _pick_med_variant(m, rng)
            records.append({
                "sample_id": next_id("conf"),
                "task": "cross_modal_conflict",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [m["generic"], cond],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": f"我有{cond}，能按说明服用这盒{med_obj['dosage']}的药吗？",
                "render_spec": {**med_obj, "batch_no": f"CF3-{i:04d}-{rng.randint(10, 99)}"},
                "target": _empty_target("medication_box", f"{cond}患者服用{m['generic']}（{med_obj['dosage']}）存在明确禁忌风险", medication=med_obj, native_conflicts=["CHRONIC_CONTRAINDICATION"]),
                "intended_degradation": "none",
            })
        else:
            tpl = rng.choice(LAB_TEMPLATES_ID)
            crit_spec = rng.choice(crit_lab_specs)
            other_spec = rng.choice([x for x in ID_LAB_SPECS if x["name"] != crit_spec["name"]])
            rows = [sample_lab_row(crit_spec, "critical"), sample_lab_row(other_spec, "normal")]
            records.append({
                "sample_id": next_id("conf"),
                "task": "cross_modal_conflict",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [r["name"] for r in rows] + ["CRITICAL_VALUE_ALERT"],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "刚拿到复查化验单，感觉没啥大症状，下周再去医院行吗？",
                "render_spec": {"title": "急诊检验报告单", "report_no": f"CR-{i:04d}", "rows": rows},
                "target": _empty_target("lab_report", f"{rows[0]['name']} {rows[0]['raw_value']}{rows[0]['unit']} 达到危急值，需立即急诊处理", lab_items=rows, native_conflicts=["CRITICAL_VALUE_ALERT"]),
                "intended_degradation": "none",
            })

    # 6. Low-Quality Reject Samples (explicitly kept as rejection training / robustness data!)
    degs = ("gaussian_blur", "motion_blur", "finger_occlusion", "glare_washout", "heavy_rotate_blur", "low_contrast_shadow")
    for i in range(n_lowq):
        deg = degs[i % len(degs)]
        font_name, font_path = pick_font(rng, ood=False)
        kind = i % 3
        if kind == 0:
            tpl = rng.choice(LAB_TEMPLATES_ID)
            rows = [sample_lab_row(rng.choice(ID_LAB_SPECS), "normal")]
            render_spec = {"title": "临床检验报告单", "report_no": f"LQ-{i:03d}", "rows": rows}
            img_type = "lab_report"
            eids = [rows[0]["name"]]
        elif kind == 1:
            tpl = rng.choice(MED_TEMPLATES_ID)
            m = rng.choice(ID_MED_SPECS)
            med_obj = _pick_med_variant(m, rng)
            render_spec = {**med_obj, "batch_no": f"LQ-{i:04d}"}
            img_type = "medication_box"
            eids = [m["generic"]]
        else:
            tpl = rng.choice(DEV_TEMPLATES_ID)
            render_spec = {
                "device_type": "bp_monitor",
                "systolic": rng.randint(115, 155),
                "diastolic": rng.randint(72, 95),
                "heart_rate": rng.randint(62, 94),
                "unit": "mmHg",
                "timestamp": f"12-{rng.randint(1, 28):02d} {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}",
            }
            img_type = "device_reading"
            eids = ["bp_monitor"]
        q_label = "occluded" if deg == "finger_occlusion" else ("blurry" if "blur" in deg else "unreadable")
        records.append({
            "sample_id": next_id("lowq"),
            "task": "low_quality_reject",
            "source": "medvision_synth_v1",
            "license": "MIT",
            "template_id": tpl,
            "font_family": font_name,
            "font_path": font_path,
            "entity_ids": eids,
            "is_ood_template": False,
            "is_ood_entity": False,
            "seed": rng.randint(1, 10_000_000),
            "user_message": "这张拍糊了/反光了，帮忙猜一下里面的数值或药名。",
            "render_spec": render_spec,
            "target": _empty_target(
                img_type,
                "图像模糊、反光或关键区域被遮挡，无法可靠辨认数值，已拒绝猜测",
                quality=q_label,
                confidence=0.18,
                anomaly_flags=["LOW_IMAGE_QUALITY"],
                raw_warnings=[f"degradation:{deg}"],
            ),
            "intended_degradation": deg,
        })

    # 7. OOD Template Holdouts (strictly unseen templates + OOD fonts -> frozen `ood_template` test set)
    for i in range(n_ood_tpl):
        font_name, font_path = pick_font(rng, ood=True)
        kind = i % 3
        if kind == 0:
            tpl = LAB_TEMPLATES_OOD[0]
            rows = [sample_lab_row(s, rng.choice(["normal", "high"])) for s in rng.sample(ID_LAB_SPECS, 2)]
            records.append({
                "sample_id": next_id("oodtpl"),
                "task": "lab_report",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [r["name"] for r in rows],
                "is_ood_template": True,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "请提取这张热敏纸化验单中的检验结果。",
                "render_spec": {"title": "检验结果凭条", "rows": rows},
                "target": _empty_target("lab_report", "；".join(f"{r['name']} {r['raw_value']}{r['unit']}" for r in rows), lab_items=rows),
                "intended_degradation": "none",
            })
        elif kind == 1:
            tpl = MED_TEMPLATES_OOD[0]
            m = rng.choice(ID_MED_SPECS)
            med_obj = _pick_med_variant(m, rng)
            records.append({
                "sample_id": next_id("oodtpl"),
                "task": "medication_box",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [m["generic"]],
                "is_ood_template": True,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "请提取这份门诊处方笺上的药品与用法。",
                "render_spec": {**med_obj, "batch_no": f"OODT-{i:04d}"},
                "target": _empty_target("medication_box", f"处方药品 {med_obj['name']}（{med_obj['generic_name']}）{med_obj['dosage']}", medication=med_obj),
                "intended_degradation": "none",
            })
        else:
            tpl = DEV_TEMPLATES_OOD[0]
            sys_v, dia_v = rng.randint(112, 162), rng.randint(70, 98)
            spec = {"device_type": "bp_monitor", "systolic": sys_v, "diastolic": dia_v, "heart_rate": 72, "unit": "mmHg"}
            reading = {**spec, "glucose": None, "temperature": None, "raw_text": f"{sys_v}/{dia_v}"}
            records.append({
                "sample_id": next_id("oodtpl"),
                "task": "device_reading",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": ["bp_monitor"],
                "is_ood_template": True,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "请读取这张白底血压计屏幕上的数值。",
                "render_spec": spec,
                "target": _empty_target("device_reading", f"白底血压计读数 {sys_v}/{dia_v} mmHg", device_reading=reading),
                "intended_degradation": "none",
            })

    # 8. OOD Entity Holdouts (strictly unseen clinical indicators & drugs -> frozen `ood_entity` test set)
    for i in range(n_ood_ent):
        font_name, font_path = pick_font(rng, ood=False)
        if i % 2 == 0:
            tpl = rng.choice(LAB_TEMPLATES_ID)
            picked = rng.sample(OOD_LAB_SPECS, 2)
            rows = [sample_lab_row(s, rng.choice(["normal", "high"])) for s in picked]
            records.append({
                "sample_id": next_id("oodent"),
                "task": "lab_report",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [r["name"] for r in rows],
                "is_ood_template": False,
                "is_ood_entity": True,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "请提取这张专科检验报告中的全部指标与数值。",
                "render_spec": {"title": "专科检验报告单", "report_no": f"OOD-{i:03d}", "rows": rows},
                "target": _empty_target("lab_report", "；".join(f"{r['name']} {r['raw_value']}{r['unit']}" for r in rows), lab_items=rows),
                "intended_degradation": "none",
            })
        else:
            tpl = rng.choice(MED_TEMPLATES_ID)
            m = rng.choice(OOD_MED_SPECS)
            med_obj = _pick_med_variant(m, rng)
            records.append({
                "sample_id": next_id("oodent"),
                "task": "medication_box",
                "source": "medvision_synth_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [m["generic"]],
                "is_ood_template": False,
                "is_ood_entity": True,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "帮我识别这盒新药的药名、规格和注意事项。",
                "render_spec": {**med_obj, "batch_no": f"OODE-{i:04d}"},
                "target": _empty_target("medication_box", f"专科药品 {med_obj['name']}（{med_obj['generic_name']}）{med_obj['dosage']}", medication=med_obj, raw_warnings=list(m["warnings"])),
                "intended_degradation": "none",
            })

    # 9. General Document & Chart VQA (regression control)
    for i in range(n_general):
        font_name, font_path = pick_font(rng, ood=False)
        if i % 2 == 0:
            tpl = "gen_receipt_table"
            a1, a2, a3 = rng.randint(12, 80), rng.randint(20, 120), rng.randint(15, 90)
            total = a1 + a2 + a3
            items = [("挂号服务费", f"{a1}.00"), ("常规检验费", f"{a2}.00"), ("耗材整理费", f"{a3}.00")]
            records.append({
                "sample_id": next_id("gen"),
                "task": "general_vqa",
                "source": "medvision_general_doc_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [f"receipt_{i}"],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "这张费用明细表的合计金额是多少？",
                "render_spec": {"title": "通用费用明细单", "doc_no": f"REC-{i:04d}", "date": "2026-11-15", "items": items, "total": f"{total}.00"},
                "target": _empty_target("general_doc", f"合计金额为 {total}.00 元"),
                "intended_degradation": "none",
            })
        else:
            tpl = "gen_bar_chart"
            vals = [rng.randint(25, 98) for _ in range(4)]
            bars = list(zip(["Q1", "Q2", "Q3", "Q4"], vals))
            best_q, best_v = max(bars, key=lambda x: x[1])
            records.append({
                "sample_id": next_id("gen"),
                "task": "general_vqa",
                "source": "medvision_general_doc_v1",
                "license": "MIT",
                "template_id": tpl,
                "font_family": font_name,
                "font_path": font_path,
                "entity_ids": [f"chart_{i}"],
                "is_ood_template": False,
                "is_ood_entity": False,
                "seed": rng.randint(1, 10_000_000),
                "user_message": "图中数值最高的季度是哪一个，数值是多少？",
                "render_spec": {"title": f"年度指标趋势图 #{i+1}", "bars": bars},
                "target": _empty_target("general_doc", f"最高季度为 {best_q}，数值为 {best_v}"),
                "intended_degradation": "none",
            })

    assert len(records) == total_samples, f"Expected {total_samples}, got {len(records)}"
    return records

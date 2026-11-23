# Twin2K 双路 P0 正式统计（deepseek-flash，概率表臂，样本外 1865 人）

统计时间：2026-11-21 00:27:30 CST。没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。1865 人官方结果只用 front `responses.jsonl`；尾巴文件只做完整性核对。1965 人由官方 P0-oos100 与官方 P0-oos1865 front 在新目录合并，没有写入原输出目录。

## 口径

这是对冻结 π 表的样本外测试：表内概率仍只用锁定的 93 人真人答案、按 deepseek-flash M0 的 (N, P) 归格估计，这批样本外的人没有参与填表，也没有用来重估 π。官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；完整性包含 table_agree 为 false 或 table_prob 为 None 的行。官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），不是总体 |p_model-p_human|。官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注。官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这批人上重估。

## 文件与完整性

{
  "front_responses": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/responses.jsonl",
    "size": 53189609,
    "mtime_epoch": 1795189282.1850374,
    "mtime_cst": "2026-11-20 23:41:22 CST",
    "sha256": "8724c64837e25bf3994e59a1ed57b1f867d9aafea4357cf623090299f86a438f"
  },
  "front_manifest": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/manifest.json",
    "size": 320,
    "mtime_epoch": 1795189282.194079,
    "mtime_cst": "2026-11-20 23:41:22 CST",
    "sha256": "824f42687506cfd6e1483832532735a322390679bf68ef2053417d80b92f578b"
  },
  "tail_responses_sanity_only": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0-oos1865-tail/twin2k_500/responses.jsonl",
    "size": 53189861,
    "mtime_epoch": 1795189298.0463932,
    "mtime_cst": "2026-11-20 23:41:38 CST",
    "sha256": "d6488e70e5c2de7e1f9a8ac4bee3e2c7f501289af9f33134a50ef7879536d0a5"
  },
  "sample_1865": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/p0-oos1865/sample_p0_oos1865.json",
    "size": 22296,
    "mtime_epoch": 1795154585.1593997,
    "mtime_cst": "2026-11-20 14:03:05 CST",
    "sha256": "27d1c32421082f23c69e7e1ee3facbaad6d3240bc081e1091ab264a863c9ec08"
  },
  "triplets_1865": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet",
    "size": 200474,
    "mtime_epoch": 1795154585.1914947,
    "mtime_cst": "2026-11-20 14:03:05 CST",
    "sha256": "18c3cc5b07e74befe9b0be4c0462749c4d77d95307f2680ae2901f2507310a0a"
  },
  "outcomes_wave4": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/data/prepro/outcomes/twin2k_500/outcomes.jsonl",
    "size": 37365000,
    "mtime_epoch": 1795067096.9898696,
    "mtime_cst": "2026-11-19 13:44:56 CST",
    "sha256": "c25aadbcde7c5b462d4316ad463f1e3dd3aef75219faf9b58a18f5358be03109"
  },
  "wave3_csv": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/p0-oos1865-wave3/wave1_3_response.csv",
    "size": 174138,
    "mtime_epoch": 1795191789.307748,
    "mtime_cst": "2026-11-21 00:23:09 CST",
    "sha256": "dce038b89db61e8e2cadbd3c1daa2624e12521970994cbf3d9faf6cd248725e7"
  }
}

{
  "subjects_match_leftover_sample": true,
  "overlap_with_oos100": [],
  "overlap_with_locked93": [],
  "inventory": {
    "n_rows": 74600,
    "n_subjects": 1865,
    "unique_subject_ids_sorted_first10": [
      "1",
      "2",
      "3",
      "4",
      "5",
      "6",
      "7",
      "8",
      "9",
      "10"
    ],
    "unique_subject_ids_sorted_last10": [
      "2046",
      "2047",
      "2048",
      "2049",
      "2050",
      "2051",
      "2053",
      "2056",
      "2057",
      "2058"
    ],
    "n_parse_error": 0,
    "n_buy_mapped": 74600,
    "n_unmapped_buy": 0,
    "parse_rate": 1.0,
    "questions_per_person_values": [
      40
    ],
    "unique_question_ids_per_person_values": [
      40
    ],
    "all_40_questions": true
  },
  "tail_sanity_ok": true,
  "tail_inventory": {
    "n_rows": 74600,
    "n_subjects": 1865,
    "unique_subject_ids_sorted_first10": [
      "1",
      "2",
      "3",
      "4",
      "5",
      "6",
      "7",
      "8",
      "9",
      "10"
    ],
    "unique_subject_ids_sorted_last10": [
      "2046",
      "2047",
      "2048",
      "2049",
      "2050",
      "2051",
      "2053",
      "2056",
      "2057",
      "2058"
    ],
    "n_parse_error": 0,
    "n_buy_mapped": 74600,
    "n_unmapped_buy": 0,
    "parse_rate": 1.0,
    "questions_per_person_values": [
      40
    ],
    "unique_question_ids_per_person_values": [
      40
    ],
    "all_40_questions": true
  },
  "front_manifest": {
    "arm": "dual-path-table-P0-oos1865",
    "dataset": "twin2k_500",
    "model": "deepseek-flash",
    "n_questions": 74600,
    "n_subjects": 1865,
    "provider": "cr",
    "questions_per_request": "all",
    "reasoning_effort": "default-omitted",
    "responses": "responses.jsonl",
    "skill_version": "P0",
    "temperature": 0.0
  },
  "oos100_protocol_self_check": {
    "ok": true,
    "checked": "official P0-oos100 purchase-rate core + wave4 six metrics reproduced exactly"
  }
}

## 解析与守表

deepseek-flash 的 P0-oos1865 在 1865 人 × 40 题上得到 74600/74600 已映射（解析率 100.0000%），未映射 0 行，parse_error 0 行。与 U < π 规则一致 74402/74600（rate_all=0.9973458445040214；table_agree 为 None 0 行），不一致 198 行。不一致方向：模型买、规则应为不买 151 行；模型不买、规则应为买 47 行。没有免费档 table 字段为 None 的行。

## 官方原始购买率与斜率（P0-oos1865，模型 buy）

官方原始购买率（已映射、用模型 `buy`，全精度）：p(0)=0.8138572905894519 (5509/6769), p(100)=0.3766425513066588 (2551/6773), p(200)=0.23879071126040602 (1635/6847)。显示用三位百分数：p(0)=81.386%，p(100)=37.664%，p(200)=23.879%。拟合 α=0.7914992923180962（se 0.01465449726743334），β=-0.011459426899288545（se 0.0001308215202664492），拟合购买率 0.6881531670227325 / 0.41230532505795303 / 0.1823679472798968。|β| / |β_human| = 0.771159279898287，其中官方 β_human=-0.01486。

这 1865 人 wave4/outcomes 真人原始购买率（全精度）：p(0)=0.8091298566996602 (5477/6769), p(100)=0.4017422117230179 (2721/6773), p(200)=0.1846063969621732 (1264/6847)。与模型 `[答案]` 逐题一致 45380/74600（0.6083109919571046）。这是样本外对照。

同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：p(0)=0.8041069581917565 (5443/6769), p(100)=0.39805108519120036 (2696/6773), p(200)=0.17379874397546372 (1190/6847)。与模型逐题一致 45577/74600（0.6109517426273459）。

若改用完全守表的 `table_choice` 作为购买（不是官方口径）：p(0)=0.814005022898508 (5510/6769), p(100)=0.3744278753875683 (2536/6773), p(200)=0.2364539214254418 (1619/6847)。已映射各题 π 的均值（期望购买率）为 0.4082558981233244（n=74600）；免费档为 0.7954542768503472（n=6769），付费档为 0.3696165470065309（n=67831）。

## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）

matched_mean_tvd=0.022010723860589814
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.6083109919571046 (45380/74600)
individual_accuracy_macro=0.6083109919571046
cross_person_pearson=0.10347108772773415
cross_person_spearman=0.10428387046853783
glass_delta=-0.11736697794542959
sd_ratio=0.5155784096857491
n_complete=1865, n_incomplete=0, n_scorable=74600, n_correct=45380, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-oos1865 / wave4 的准确率约 0.608，Pearson=0.103 偏低，SD ratio=0.516 小于 1，Glass Δ=-0.117；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）

matched_mean_tvd=0.015428954423592493
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.6109517426273459 (45577/74600)
individual_accuracy_macro=0.6109517426273459
cross_person_pearson=0.1086381690316095
cross_person_spearman=0.11019024153494036
glass_delta=-0.05558963719708881
sd_ratio=0.5250090795564426
n_complete=1865, n_incomplete=0, n_scorable=74600, n_correct=45577, n_unmapped_model=0

## 需求分档与价格泄漏

P0-oos1865 的 N 分布（0–4）为 2873/6275/22046/36330/7076，均值 2.515563002680965，众数是 3。需求对档位（tier）的斜率是 -0.03861036865087565（cluster-robust se 0.0011378481633822076）。


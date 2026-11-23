# Twin2K 双路 P0 正式统计（deepseek-flash，概率表臂，样本外 1965 人）

统计时间：2026-11-21 00:27:30 CST。没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。1865 人官方结果只用 front `responses.jsonl`；尾巴文件只做完整性核对。1965 人由官方 P0-oos100 与官方 P0-oos1865 front 在新目录合并，没有写入原输出目录。

## 口径

这是对冻结 π 表的样本外测试：表内概率仍只用锁定的 93 人真人答案、按 deepseek-flash M0 的 (N, P) 归格估计，这批样本外的人没有参与填表，也没有用来重估 π。官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；完整性包含 table_agree 为 false 或 table_prob 为 None 的行。官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），不是总体 |p_model-p_human|。官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注。官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这批人上重估。

## 文件与完整性

{
  "combined_responses": {
    "path": "/tmp/p0-oos1965/responses.jsonl",
    "size": 56048732,
    "mtime_epoch": 1795192213.5449808,
    "mtime_cst": "2026-11-21 00:30:13 CST",
    "sha256": "dc03cef633d1889a317f69edfba5416a0341066a9525902a29609a879426c86c",
    "n_rows": 78600,
    "n_subjects": 1965
  },
  "combined_manifest": {
    "path": "/tmp/p0-oos1965/manifest.json",
    "size": 598,
    "mtime_epoch": 1795192213.6265414,
    "mtime_cst": "2026-11-21 00:30:13 CST",
    "sha256": "4c761c519935d593dfc3f964c6e4217f54692b15ac8ab3467cb95edc7b6033cb"
  },
  "oos100_responses": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl",
    "size": 2859123,
    "mtime_epoch": 1795150792.6022947,
    "mtime_cst": "2026-11-20 12:59:52 CST",
    "sha256": "4a3d273e2f9720af09423cf83b8c2a0215a738df8e22476267bd7aeceafb1709"
  },
  "oos100_manifest": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/manifest.json",
    "size": 317,
    "mtime_epoch": 1795150792.608081,
    "mtime_cst": "2026-11-20 12:59:52 CST",
    "sha256": "8b3a817452f14572780f0b689c512fa18cfe9b76f373385affa15ceb61b931ce"
  },
  "front_1865_responses": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/responses.jsonl",
    "size": 53189609,
    "mtime_epoch": 1795189282.1850374,
    "mtime_cst": "2026-11-20 23:41:22 CST",
    "sha256": "8724c64837e25bf3994e59a1ed57b1f867d9aafea4357cf623090299f86a438f"
  },
  "front_1865_manifest": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/manifest.json",
    "size": 320,
    "mtime_epoch": 1795189282.194079,
    "mtime_cst": "2026-11-20 23:41:22 CST",
    "sha256": "824f42687506cfd6e1483832532735a322390679bf68ef2053417d80b92f578b"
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
  "n_unique_subjects": 1965,
  "n_rows": 78600,
  "overlap_1865_100": [],
  "overlap_1865_93": [],
  "overlap_100_93": [],
  "inventory": {
    "n_rows": 78600,
    "n_subjects": 1965,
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
      "2047",
      "2048",
      "2049",
      "2050",
      "2051",
      "2052",
      "2053",
      "2056",
      "2057",
      "2058"
    ],
    "n_parse_error": 0,
    "n_buy_mapped": 78600,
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
  "oos100_protocol_self_check": {
    "ok": true,
    "checked": "official P0-oos100 purchase-rate core + wave4 six metrics reproduced exactly"
  }
}

## 解析与守表

deepseek-flash 的 P0-oos1965 在 1965 人 × 40 题上得到 78600/78600 已映射（解析率 100.0000%），未映射 0 行，parse_error 0 行。与 U < π 规则一致 78389/78600（rate_all=0.9973155216284987；table_agree 为 None 4 行），不一致 207 行。不一致方向：模型买、规则应为不买 157 行；模型不买、规则应为买 50 行。免费档且 table_agree/table_choice/table_prob 为 None 的行有 4 行，涉及 subject_id=['897']。

## 官方原始购买率与斜率（P0-oos1965，模型 buy）

官方原始购买率（已映射、用模型 `buy`，全精度）：p(0)=0.8136802349979018 (5817/7149), p(100)=0.37687036778072996 (2695/7151), p(200)=0.2384381057878704 (1722/7222)。显示用三位百分数：p(0)=81.368%，p(100)=37.687%，p(200)=23.844%。拟合 α=0.7941214258297181（se 0.014592929368039619），β=-0.011494694052350653（se 0.00013181979034621732），拟合购买率 0.6887155948383485 / 0.4120861535665126 / 0.18170812689641713。|β| / |β_human| = 0.7735325741824127，其中官方 β_human=-0.01486。

这 1965 人 wave4/outcomes 真人原始购买率（全精度）：p(0)=0.809903483004616 (5790/7149), p(100)=0.40344007831072576 (2885/7151), p(200)=0.18526723899196898 (1338/7222)。与模型 `[答案]` 逐题一致 47830/78600（0.6085241730279898）。这是样本外对照。

同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：p(0)=0.8045880542733249 (5752/7149), p(100)=0.39924486085862115 (2855/7151), p(200)=0.1728053170866796 (1248/7222)。与模型逐题一致 48076/78600（0.6116539440203562）。

若改用完全守表的 `table_choice` 作为购买（不是官方口径）：p(0)=0.8141357592722184 (5817/7145), p(100)=0.37477275905467766 (2680/7151), p(200)=0.2360841872057602 (1705/7222)。已映射各题 π 的均值（期望购买率）为 0.4082958420275841（n=78596）；免费档为 0.7957662701189644（n=7145），付费档为 0.3695493415067668（n=71451）。

## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）

matched_mean_tvd=0.022137404580152675
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.6085241730279898 (47830/78600)
individual_accuracy_macro=0.6085241730279898
cross_person_pearson=0.1023339722380688
cross_person_spearman=0.10292348755625928
glass_delta=-0.12247292056626885
sd_ratio=0.5138479931717846
n_complete=1965, n_incomplete=0, n_scorable=78600, n_correct=47830, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-oos1965 / wave4 的准确率约 0.609，Pearson=0.102 偏低，SD ratio=0.514 小于 1，Glass Δ=-0.122；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）

matched_mean_tvd=0.015343511450381684
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.6116539440203562 (48076/78600)
individual_accuracy_macro=0.6116539440203563
cross_person_pearson=0.10841240929004015
cross_person_spearman=0.10865438206667415
glass_delta=-0.059727786198243364
sd_ratio=0.5237983948767584
n_complete=1965, n_incomplete=0, n_scorable=78600, n_correct=48076, n_unmapped_model=0

## 需求分档与价格泄漏

P0-oos1965 的 N 分布（0–4）为 3027/6579/23151/38403/7440，均值 2.517175572519084，众数是 3。需求对档位（tier）的斜率是 -0.03882424385238512（cluster-robust se 0.0011025900942318065）。


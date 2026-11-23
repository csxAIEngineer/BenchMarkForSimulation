# Twin2K 双路 P0 正式统计（gemini-3.8-flash，概率表臂，样本内 93 人）

统计时间：2026-11-21 01:32:17 CST。没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。官方结果只用 front `responses.jsonl`；尾巴文件只记录哈希，不作官方口径。没有启动 1965 人样本外，也没有启动其他模型、GLM 或 T2。没有 git commit。

## 口径

官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；完整性包含 table_agree 为 false 或 table_prob 为 None 的行。官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），不是总体 |p_model-p_human|。官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注，不是默认表。官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这 93 人上重估，也不用这些参考点填 π 表。因为填表用的就是这锁定的 93 人，下面所有与这 93 人真人答案的对照都是样本内，不能当成样本外验证。

## 文件与完整性

{
  "gemini_front_responses": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.8-flash__dual-path-P0/twin2k_500/responses.jsonl",
    "size": 2804112,
    "mtime_epoch": 1795194963.563481,
    "mtime_cst": "2026-11-21 01:16:03 CST",
    "sha256": "ba4cd31e34f88d96a9e9232415f096eda2ec3d498888ca01c1425834c8c26e32"
  },
  "gemini_tail_responses_not_official": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.8-flash__dual-path-P0-tail/twin2k_500/responses.jsonl",
    "size": 2805551,
    "mtime_epoch": 1795194935.641291,
    "mtime_cst": "2026-11-21 01:15:35 CST",
    "sha256": "298d9a1ff96d1ac97432bc447a04adee5767b0b6c28f7975e431665e7684b2df"
  },
  "official_sample": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/prepro/twin2k_500/sample.json",
    "size": 15773,
    "mtime_epoch": 1795067096.923621,
    "mtime_cst": "2026-11-19 13:44:56 CST",
    "sha256": "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd"
  },
  "official_triplets": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/evaluate/triplets.parquet",
    "file_sha256": "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061",
    "content_sha256": "5ab41b0772a5b26e5802a2236e0e9ae955b6cf2e4b4a72e963a36c53ca853433",
    "n_rows": 3720,
    "n_subjects": 93,
    "n_products": 40,
    "n_free": 341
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
  },
  "official_stats_script": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/dual_path_p0_oos1865_stats.py",
    "size": 55043,
    "mtime_epoch": 1795192045.7377276,
    "mtime_cst": "2026-11-21 00:27:25 CST",
    "sha256": "04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579"
  },
  "this_script": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/dual_path_p0_gemini38_insample_stats.py",
    "size": 36804,
    "mtime_epoch": 1795195937.265182,
    "mtime_cst": "2026-11-21 01:32:17 CST",
    "sha256": "382117f1b37ff07558c04ed2e9d103ad79fdf1eb5b32b6e0a72054773770d965"
  },
  "deepseek_p0_responses_selfcheck": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl",
    "size": 2655968,
    "mtime_epoch": 1795140623.2938168,
    "mtime_cst": "2026-11-20 10:10:23 CST",
    "sha256": "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15"
  }
}

{
  "used_official_front_only": true,
  "did_not_use_tail_as_official": true,
  "n_rows": 3720,
  "n_subjects": 93,
  "all_40_questions": true,
  "n_parse_error": 0,
  "n_unmapped_buy": 0,
  "subjects_match_official_sample": true,
  "did_not_start_oos1965": true,
  "did_not_start_other_model": true,
  "did_not_overwrite_protected": true,
  "deepseek_insample93_self_check_ok": true,
  "oos100_optional_self_check_ok": true
}

## 解析与守表

gemini-3.8-flash 的 P0-insample93 在 93 人 × 40 题上得到 3720/3720 已映射（解析率 100.0000%），未映射 0 行，parse_error 0 行。与 U < π 规则一致 3713/3720（rate_all=0.9981182795698925；table_agree 为 None 0 行），不一致 7 行。不一致方向：模型买、规则应为不买 7 行；模型不买、规则应为买 0 行。没有免费档 table 字段为 None 的行。

## 官方原始购买率与斜率（P0-insample93，模型 buy）

官方原始购买率（已映射、用模型 `buy`，全精度）：p(0)=0.7624633431085044 (260/341), p(100)=0.26582278481012656 (84/316), p(200)=0.14325842696629212 (51/356)。显示用三位百分数：p(0)=76.246%，p(100)=26.582%，p(200)=14.326%。拟合 α=0.6434435058283882（se 0.06424721079299459），β=-0.014118107783698725（se 0.0006592432811099987），拟合购买率 0.6555314544467725 / 0.31683240378412286 / 0.10154468256225369。|β| / |β_human| = 0.950074548028178，其中官方 β_human=-0.01486。

这 93 人 wave4/outcomes 真人原始购买率（全精度）：p(0)=0.8005865102639296 (273/341), p(100)=0.33860759493670883 (107/316), p(200)=0.1348314606741573 (48/356)。与模型 `[答案]` 逐题一致 2376/3720（0.6387096774193548）。这是样本内对照，不能当成样本外验证。

同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：p(0)=0.7712609970674487 (263/341), p(100)=0.3639240506329114 (115/316), p(200)=0.09550561797752809 (34/356)。与模型逐题一致 2411/3720（0.6481182795698924）。

若改用完全守表的 `table_choice` 作为购买（不是官方口径）：p(0)=0.7624633431085044 (260/341), p(100)=0.26582278481012656 (84/316), p(200)=0.1404494382022472 (50/356)。已映射各题 π 的均值（期望购买率）为 0.34458333333333335（n=3720）；免费档为 0.7631378299120235（n=341），付费档为 0.3023438887244747（n=3379）。

## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）

matched_mean_tvd=0.06559139784946237
matched_mean_top1_acc=0.975
individual_accuracy_micro=0.6387096774193548 (2376/3720)
individual_accuracy_macro=0.6387096774193548
cross_person_pearson=0.21425347762897398
cross_person_spearman=0.1775944986413975
glass_delta=-0.3464569740262382
sd_ratio=0.5080078276180314
n_complete=93, n_incomplete=0, n_scorable=3720, n_correct=2376, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-insample93 / wave4 的准确率约 0.639，Pearson=0.214 偏低，SD ratio=0.508 小于 1，Glass Δ=-0.346；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）

matched_mean_tvd=0.06586021505376344
matched_mean_top1_acc=0.975
individual_accuracy_micro=0.6481182795698924 (2411/3720)
individual_accuracy_macro=0.6481182795698924
cross_person_pearson=0.18802837601986006
cross_person_spearman=0.1492872271340729
glass_delta=-0.3895491702659079
sd_ratio=0.5465968057905286
n_complete=93, n_incomplete=0, n_scorable=3720, n_correct=2411, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-insample93 / wave3（非默认） 的准确率约 0.648，Pearson=0.188 偏低，SD ratio=0.547 小于 1，Glass Δ=-0.390；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 需求分档与价格泄漏

P0-insample93 的 N 分布（0–4）为 286/699/1329/1069/337，均值 2.1268817204301076，众数是 2。需求对档位（tier）的斜率是 -0.03990201268449434（cluster-robust se 0.005045957599547162）。


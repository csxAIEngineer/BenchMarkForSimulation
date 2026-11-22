# Twin2K 双路 P0 正式统计（gemini-3.5-flash，概率表臂，样本内 93 人）

统计时间：2026-11-21 17:31:17 CST。没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。官方结果只用 front `responses.jsonl`；尾巴文件只记录哈希，不作官方口径。没有启动 1965 人样本外，也没有启动其他模型、GLM 或 T2。没有 git commit。

## 口径

官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；完整性包含 table_agree 为 false 或 table_prob 为 None 的行。官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），不是总体 |p_model-p_human|。官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注，不是默认表。官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这 93 人上重估，也不用这些参考点填 π 表。因为填表用的就是这锁定的 93 人，下面所有与这 93 人真人答案的对照都是样本内，不能当成样本外验证。

## 文件与完整性

{
  "gemini_front_responses": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.5-flash__dual-path-P0/twin2k_500/responses.jsonl",
    "size": 2671019,
    "mtime_epoch": 1795252651.989424,
    "mtime_cst": "2026-11-21 17:17:31 CST",
    "sha256": "7e3f80aef3e29b9800666be7c5a2ceea1ddf77f3c463ab8c3fc46432b2a4dad6"
  },
  "gemini_front_manifest": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.5-flash__dual-path-P0/twin2k_500/manifest.json",
    "size": 311,
    "mtime_epoch": 1795252651.9916089,
    "mtime_cst": "2026-11-21 17:17:31 CST",
    "sha256": "9511e591317ffce4cc6e001618ceaf939f670b19f8acd6cf2db8d54b340e93b4"
  },
  "gemini_tail_responses_not_official": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.5-flash__dual-path-P0-tail/twin2k_500/responses.jsonl",
    "size": 2671019,
    "mtime_epoch": 1795252673.6125703,
    "mtime_cst": "2026-11-21 17:17:53 CST",
    "sha256": "274ba5eb020c5fd185724be257694c5442dcc264020f08560a48d3a046452708"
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
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/dual_path_p0_gemini35_insample_stats.py",
    "size": 42508,
    "mtime_epoch": 1795253460.9358435,
    "mtime_cst": "2026-11-21 17:31:00 CST",
    "sha256": "423c3aac2fafe72e90d052c93de3c5e82609411ac306088af7a2c3c1600192ad"
  },
  "deepseek_combined_1965_selfcheck": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/p0-oos1965/responses.jsonl",
    "size": 56048732,
    "mtime_epoch": 1795192213.6262493,
    "mtime_cst": "2026-11-21 00:30:13 CST",
    "sha256": "dc03cef633d1889a317f69edfba5416a0341066a9525902a29609a879426c86c"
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
  "skill_version": "P0",
  "arm": "dual-path-table-P0",
  "model": "gemini-3.5-flash",
  "subjects_match_official_sample": true,
  "did_not_start_oos1965": true,
  "did_not_start_other_model": true,
  "did_not_overwrite_protected": true,
  "deepseek_combined_1965_self_check_ok": true,
  "front_manifest": {
    "arm": "dual-path-table-P0",
    "dataset": "twin2k_500",
    "model": "gemini-3.5-flash",
    "n_questions": 3720,
    "n_subjects": 93,
    "provider": "cr",
    "questions_per_request": "all",
    "reasoning_effort": "default-omitted",
    "responses": "responses.jsonl",
    "skill_version": "P0",
    "temperature": 0.0
  },
  "inventory": {
    "n_rows": 3720,
    "n_subjects": 93,
    "unique_subject_ids_sorted_first10": [
      "26",
      "75",
      "78",
      "114",
      "172",
      "209",
      "215",
      "233",
      "236",
      "285"
    ],
    "unique_subject_ids_sorted_last10": [
      "1976",
      "1985",
      "1990",
      "1995",
      "2007",
      "2013",
      "2016",
      "2043",
      "2054",
      "2055"
    ],
    "n_parse_error": 0,
    "n_buy_mapped": 3720,
    "n_unmapped_buy": 0,
    "parse_rate": 1.0,
    "questions_per_person_values": [
      40
    ],
    "unique_question_ids_per_person_values": [
      40
    ],
    "all_40_questions": true
  }
}

## 解析与守表

gemini-3.5-flash 的 P0-insample93 在 93 人 × 40 题上得到 3720/3720 已映射（解析率 100.0000%），未映射 0 行，parse_error 0 行。与 U < π 规则一致 3720/3720（rate_all=1.0；table_agree 为 None 0 行），不一致 0 行。没有免费档 table 字段为 None 的行。

## 官方原始购买率与斜率（P0-insample93，模型 buy）

官方原始购买率（已映射、用模型 `buy`，全精度）：p(0)=0.8152492668621701 (278/341), p(100)=0.34177215189873417 (108/316), p(200)=0.16292134831460675 (58/356)。显示用三位百分数：p(0)=81.525%，p(100)=34.177%，p(200)=16.292%。拟合 α=0.8908811435672361（se 0.07423338343163462），β=-0.013656200361798255（se 0.0006559004496538275），拟合购买率 0.7090719761916182 / 0.3834952263421493 / 0.13700884823020743。|β| / |β_human| = 0.9189906030819821，其中官方 β_human=-0.01486。

这 93 人 wave4/outcomes 真人原始购买率（全精度）：p(0)=0.8005865102639296 (273/341), p(100)=0.33860759493670883 (107/316), p(200)=0.1348314606741573 (48/356)。与模型 `[答案]` 逐题一致 2348/3720（0.6311827956989248）。这是样本内对照，不能当成样本外验证。

同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：p(0)=0.7712609970674487 (263/341), p(100)=0.3639240506329114 (115/316), p(200)=0.09550561797752809 (34/356)。与模型逐题一致 2369/3720（0.6368279569892473）。

若改用完全守表的 `table_choice` 作为购买（不是官方口径）：p(0)=0.8152492668621701 (278/341), p(100)=0.34177215189873417 (108/316), p(200)=0.16292134831460675 (58/356)。已映射各题 π 的均值（期望购买率）为 0.4028548387096775（n=3720）；免费档为 0.8093255131964809（n=341），付费档为 0.36183486238532114（n=3379）。

## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）

matched_mean_tvd=0.04892473118279571
matched_mean_top1_acc=0.975
individual_accuracy_micro=0.6311827956989248 (2348/3720)
individual_accuracy_macro=0.6311827956989248
cross_person_pearson=0.2296942815209178
cross_person_spearman=0.22584401897607034
glass_delta=0.020787418441574345
sd_ratio=0.5257721258666039
n_complete=93, n_incomplete=0, n_scorable=3720, n_correct=2348, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-insample93 / wave4 的准确率约 0.631，Pearson=0.230 偏低，SD ratio=0.526 小于 1，Glass Δ=0.021；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）

matched_mean_tvd=0.04704301075268817
matched_mean_top1_acc=0.975
individual_accuracy_micro=0.6368279569892473 (2369/3720)
individual_accuracy_macro=0.6368279569892473
cross_person_pearson=0.15959455027209016
cross_person_spearman=0.16233042664509198
glass_delta=0.0055916148841999415
sd_ratio=0.5657105047374684
n_complete=93, n_incomplete=0, n_scorable=3720, n_correct=2369, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-insample93 / wave3（非默认） 的准确率约 0.637，Pearson=0.160 偏低，SD ratio=0.566 小于 1，Glass Δ=0.006；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 需求分档与价格泄漏

P0-insample93 的 N 分布（0–4）为 231/416/944/1418/711，均值 2.5274193548387096，众数是 3。需求对档位（tier）的斜率是 -0.0374764448047662（cluster-robust se 0.005615309417009592）。


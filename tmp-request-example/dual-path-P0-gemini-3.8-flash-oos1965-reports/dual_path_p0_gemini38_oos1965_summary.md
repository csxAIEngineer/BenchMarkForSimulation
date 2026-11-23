# Twin2K 双路 P0 正式统计（gemini-3.8-flash，概率表臂，样本外 1965 人）

统计时间：2026-11-21 14:12:31 CST。没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。官方结果只用 front `responses.jsonl`；尾巴文件只做完整性核对，不作官方口径。没有启动下一个官方模型、GLM 或 T2。没有 git commit。

## 口径

这是对冻结 π 表的样本外测试：表内概率仍只用锁定的 93 人真人答案估计，这 1965 人没有参与填表，也没有用来重估 π。官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；完整性包含 table_agree 为 false 或 table_prob 为 None 的行。官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），不是总体 |p_model-p_human|。官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注，不是默认表。官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这批人上重估。

## 文件与完整性

{
  "front_responses": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965/twin2k_500/responses.jsonl",
    "size": 59232067,
    "mtime_epoch": 1795240038.8190672,
    "mtime_cst": "2026-11-21 13:47:18 CST",
    "sha256": "1eb7e5d9bfab9da6cff757392c1e09f21374adc15c7559ae0e4505d286c39329"
  },
  "front_manifest": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965/twin2k_500/manifest.json",
    "size": 322,
    "mtime_epoch": 1795240038.8257146,
    "mtime_cst": "2026-11-21 13:47:18 CST",
    "sha256": "21dd59fe5f46ff4af5b69bcacfed319ec95a4c1bfa46838efe1abdf749d94d54"
  },
  "tail_responses_sanity_only": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965-tail/twin2k_500/responses.jsonl",
    "size": 59232679,
    "mtime_epoch": 1795240003.0737848,
    "mtime_cst": "2026-11-21 13:46:43 CST",
    "sha256": "77f12db8247235e9b5f98c0e9c90270e616527b56a6cc21ad02c5e8def621ce2"
  },
  "tail_manifest_sanity_only": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965-tail/twin2k_500/manifest.json",
    "size": 327,
    "mtime_epoch": 1795240003.083858,
    "mtime_cst": "2026-11-21 13:46:43 CST",
    "sha256": "28675da947b7c74fdf9a6b00293d1fab911537d1969475ec0d5a8e8617dadc3c"
  },
  "sample_1965": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/p0-oos1965-prep/sample_p0_oos1965.json",
    "size": 23586,
    "mtime_epoch": 1795193126.9886901,
    "mtime_cst": "2026-11-21 00:45:26 CST",
    "sha256": "e636404b7d1abeebfde871b9e5a61dc9e9f2ccc286ee63c126e9738b95bd3715"
  },
  "triplets_1965": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/tmp-request-example/p0-oos1965-prep/triplets_p0_oos1965.parquet",
    "size": 210782,
    "mtime_epoch": 1795193127.0197444,
    "mtime_cst": "2026-11-21 00:45:27 CST",
    "sha256": "28cd772487df94c088acf84830a4e4397a73eef2edb84a38a716ce354c2f2618"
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
  "subjects_match_official_1965_sample": true,
  "overlap_with_locked93": [],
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
  "tail_sanity_ok": true,
  "tail_inventory": {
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
  "front_manifest": {
    "arm": "dual-path-table-P0-oos1965",
    "dataset": "twin2k_500",
    "model": "gemini-3.8-flash",
    "n_questions": 78600,
    "n_subjects": 1965,
    "provider": "cr",
    "questions_per_request": "all",
    "reasoning_effort": "default-omitted",
    "responses": "responses.jsonl",
    "skill_version": "P0",
    "temperature": 0.0
  },
  "deepseek_1965_protocol_self_check": {
    "ok": true,
    "official_functions_script_sha256": "04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579",
    "deepseek_oos1965_wave4_and_wave3_reproduced_exactly": true,
    "wave3_uncoded": 0,
    "gemini_front_subjects": 1965,
    "gemini_front_rows": 78600,
    "gemini_front_parse_errors": 0,
    "tail_sanity_ok": true
  }
}

## 解析与守表

gemini-3.8-flash 的 P0-oos1965 在 1965 人 × 40 题上得到 78600/78600 已映射（解析率 100.0000%），未映射 0 行，parse_error 0 行。与 U < π 规则一致 78424/78600（rate_all=0.9977608142493639；table_agree 为 None 0 行），不一致 176 行。不一致方向：模型买、规则应为不买 158 行；模型不买、规则应为买 18 行。没有免费档 table 字段为 None 的行。

## 官方原始购买率与斜率（P0-oos1965，模型 buy）

官方原始购买率（已映射、用模型 `buy`，全精度）：p(0)=0.7749335571408589 (5540/7149), p(100)=0.2926863375751643 (2093/7151), p(200)=0.16878980891719744 (1219/7222)。显示用三位百分数：p(0)=77.493%，p(100)=29.269%，p(200)=16.879%。拟合 α=0.694918658990101（se 0.014261159237468889），β=-0.013727345690570832（se 0.00013502301778300338），拟合购买率 0.667060212244201 / 0.3367489430354274 / 0.11399677024369634。|β| / |β_human| = 0.9237783102672161，其中官方 β_human=-0.01486。

这 1965 人 wave4/outcomes 真人原始购买率（全精度）：p(0)=0.809903483004616 (5790/7149), p(100)=0.40344007831072576 (2885/7151), p(200)=0.18526723899196898 (1338/7222)。与模型 `[答案]` 逐题一致 48726/78600（0.6199236641221374）。这是样本外对照。

同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：p(0)=0.8045880542733249 (5752/7149), p(100)=0.39924486085862115 (2855/7151), p(200)=0.1728053170866796 (1248/7222)。与模型逐题一致 48954/78600（0.622824427480916）。

若改用完全守表的 `table_choice` 作为购买（不是官方口径）：p(0)=0.7742341586235837 (5535/7149), p(100)=0.2897496853586911 (2072/7151), p(200)=0.16712821932982552 (1207/7222)。已映射各题 π 的均值（期望购买率）为 0.3532143765903308（n=78600）；免费档为 0.7721891173590711（n=7149），付费档为 0.31129403367342656（n=71451）。

## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）

matched_mean_tvd=0.08323155216284987
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.6199236641221374 (48726/78600)
individual_accuracy_macro=0.6199236641221374
cross_person_pearson=0.1285153700789387
cross_person_spearman=0.13664986154559236
glass_delta=-0.4803464306621884
sd_ratio=0.43567170899836244
n_complete=1965, n_incomplete=0, n_scorable=78600, n_correct=48726, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-oos1965 / wave4 的准确率约 0.620，Pearson=0.129 偏低，SD ratio=0.436 小于 1，Glass Δ=-0.480；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）

matched_mean_tvd=0.07216284987277354
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.622824427480916 (48954/78600)
individual_accuracy_macro=0.6228244274809159
cross_person_pearson=0.12631407080003093
cross_person_spearman=0.12903921423064726
glass_delta=-0.4245313324767367
sd_ratio=0.44410826722887575
n_complete=1965, n_incomplete=0, n_scorable=78600, n_correct=48954, n_unmapped_model=0

对照用户解读框架（非官方口径，仅一句）：P0-oos1965 / wave3（非默认） 的准确率约 0.623，Pearson=0.126 偏低，SD ratio=0.444 小于 1，Glass Δ=-0.425；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 需求分档与价格泄漏

P0-oos1965 的 N 分布（0–4）为 5886/13931/27580/23462/7741，均值 2.1684605597964377，众数是 2。需求对档位（tier）的斜率是 -0.04285237857731279（cluster-robust se 0.0012558885993589359）。


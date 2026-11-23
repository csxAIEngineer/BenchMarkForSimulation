# Twin2K 双路 P0 正式统计（gemini-3.5-flash，概率表臂，样本外 1965 人）

统计时间：2026-11-22 08:43:28 CST。没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。官方结果只用 front `responses.jsonl`；尾巴文件只做完整性核对，不作官方口径。没有启动 deepseek-v4-flash 或下一个官方模型。没有 git commit。没有使用 uv。

## 口径

这是对冻结 π 表的样本外测试：表内概率仍只用锁定的 93 人真人答案估计，这 1965 人没有参与填表，也没有用来重估 π。官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；完整性包含 table_agree 为 false 或 table_prob 为 None 的行。未映射或缺失的 `[答案]` 按 official_six_metrics 的既有规则处理，不另编口径。官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），不是总体 |p_model-p_human|。官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注，不是默认表。官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这批人上重估。

## 文件与完整性

{
  "front_responses": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.5-flash__dual-path-P0-oos1965/twin2k_500/responses.jsonl",
    "size": 56640698,
    "mtime_epoch": 1795290397.707104,
    "mtime_cst": "2026-11-22 03:46:37 CST",
    "sha256": "c03267652de6fb03b1c4984e096e1948b42db4e0650d1bb292ea868adb9c4030"
  },
  "front_manifest": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.5-flash__dual-path-P0-oos1965/twin2k_500/manifest.json",
    "size": 322,
    "mtime_epoch": 1795290397.7151947,
    "mtime_cst": "2026-11-22 03:46:37 CST",
    "sha256": "ab9aae10dc7d10e13b0abcbe77822155ebed52421c3a45e513f4f633df911880"
  },
  "tail_responses_sanity_only": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.5-flash__dual-path-P0-oos1965-tail/twin2k_500/responses.jsonl",
    "size": 56634435,
    "mtime_epoch": 1795290483.5014737,
    "mtime_cst": "2026-11-22 03:48:03 CST",
    "sha256": "891a6dc244eab87fd6418cd16af16e8f1c3d520f505fe006819392608bb942e9"
  },
  "tail_manifest_sanity_only": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/gemini-3.5-flash__dual-path-P0-oos1965-tail/twin2k_500/manifest.json",
    "size": 327,
    "mtime_epoch": 1795290483.5093467,
    "mtime_cst": "2026-11-22 03:48:03 CST",
    "sha256": "ee56433ec1ef92741fb421af4376c3fd9154514f55a0ecb2d495442d8e4f2546"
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
  },
  "cache_shared": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/cache/gemini-3.5-flash__dual-path-P0-oos1965/twin2k_500",
    "exists": true,
    "n_files": 1960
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
    "n_parse_error": 7,
    "n_buy_mapped": 78592,
    "n_unmapped_buy": 8,
    "parse_rate": 0.9999109414758269,
    "questions_per_person_values": [
      40
    ],
    "unique_question_ids_per_person_values": [
      40
    ],
    "all_40_questions": true
  },
  "front_jsonl_parse_errors": 0,
  "front_issue_details": {
    "n_parse_error": 7,
    "parse_errors": [
      {
        "subject_id": "331",
        "question_id": "QID9_23",
        "parse_error": "missing answer for QID9_23",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_23"
      },
      {
        "subject_id": "449",
        "question_id": "QID9_40",
        "parse_error": "missing answer for QID9_40",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_40"
      },
      {
        "subject_id": "755",
        "question_id": "QID9_27",
        "parse_error": "missing answer for QID9_27",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_27"
      },
      {
        "subject_id": "925",
        "question_id": "QID9_33",
        "parse_error": "missing answer for QID9_33",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_33"
      },
      {
        "subject_id": "962",
        "question_id": "QID9_23",
        "parse_error": "missing answer for QID9_23",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_23"
      },
      {
        "subject_id": "1205",
        "question_id": "QID9_15",
        "parse_error": "missing answer for QID9_15",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_15"
      },
      {
        "subject_id": "1826",
        "question_id": "QID9_9",
        "parse_error": "missing answer for QID9_9",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_9"
      }
    ],
    "parse_error_subjects": [
      "331",
      "449",
      "755",
      "925",
      "962",
      "1205",
      "1826"
    ],
    "n_unmapped_buy": 8,
    "unmapped_buy": [
      {
        "subject_id": "331",
        "question_id": "QID9_23",
        "buy": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 0,
        "price": "0.00",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "449",
        "question_id": "QID9_40",
        "buy": null,
        "parse_error": "missing answer for QID9_40",
        "unmapped_reason": "missing answer for QID9_40",
        "answer": "",
        "tier": 1,
        "price": "1.30",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "755",
        "question_id": "QID9_27",
        "buy": null,
        "parse_error": "missing answer for QID9_27",
        "unmapped_reason": "missing answer for QID9_27",
        "answer": "",
        "tier": 0,
        "price": "0.00",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "762",
        "question_id": "QID9_22",
        "buy": null,
        "parse_error": null,
        "unmapped_reason": "unmapped dual-path fields: answer",
        "answer": "[需求] 1. 家里没养猫\n[价格] 3. 价格挺便宜\n[答案] 不微",
        "tier": 4,
        "price": "0.70",
        "table_agree": null,
        "table_choice": "B",
        "table_prob": 25
      },
      {
        "subject_id": "925",
        "question_id": "QID9_33",
        "buy": null,
        "parse_error": "missing answer for QID9_33",
        "unmapped_reason": "missing answer for QID9_33",
        "answer": "",
        "tier": 10,
        "price": "12.96",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "962",
        "question_id": "QID9_23",
        "buy": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 3,
        "price": "4.96",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1205",
        "question_id": "QID9_15",
        "buy": null,
        "parse_error": "missing answer for QID9_15",
        "unmapped_reason": "missing answer for QID9_15",
        "answer": "",
        "tier": 4,
        "price": "10.59",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1826",
        "question_id": "QID9_9",
        "buy": null,
        "parse_error": "missing answer for QID9_9",
        "unmapped_reason": "missing answer for QID9_9",
        "answer": "",
        "tier": 6,
        "price": "35.00",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      }
    ],
    "unmapped_buy_subjects": [
      "331",
      "449",
      "755",
      "762",
      "925",
      "962",
      "1205",
      "1826"
    ],
    "n_unmapped_need": 8,
    "unmapped_need": [
      {
        "subject_id": "331",
        "question_id": "QID9_23",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 0,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "449",
        "question_id": "QID9_40",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_40",
        "unmapped_reason": "missing answer for QID9_40",
        "answer": "",
        "tier": 1,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "755",
        "question_id": "QID9_27",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_27",
        "unmapped_reason": "missing answer for QID9_27",
        "answer": "",
        "tier": 0,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "925",
        "question_id": "QID9_33",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_33",
        "unmapped_reason": "missing answer for QID9_33",
        "answer": "",
        "tier": 10,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "962",
        "question_id": "QID9_23",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 3,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1205",
        "question_id": "QID9_15",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_15",
        "unmapped_reason": "missing answer for QID9_15",
        "answer": "",
        "tier": 4,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1826",
        "question_id": "QID9_9",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_9",
        "unmapped_reason": "missing answer for QID9_9",
        "answer": "",
        "tier": 6,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1943",
        "question_id": "QID9_29",
        "buy": 1,
        "need_intensity": null,
        "price_intensity": 4,
        "parse_error": null,
        "unmapped_reason": "unmapped dual-path fields: need",
        "answer": "[num] 1. 不爱喝淡啤\n[价格] 4. 超级便宜\n[答案] 买",
        "tier": 1,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      }
    ],
    "n_unmapped_need_mapped_buy": 1,
    "unmapped_need_mapped_buy": [
      {
        "subject_id": "1943",
        "question_id": "QID9_29",
        "buy": 1,
        "need_intensity": null,
        "price_intensity": 4,
        "parse_error": null,
        "unmapped_reason": "unmapped dual-path fields: need",
        "answer": "[num] 1. 不爱喝淡啤\n[价格] 4. 超级便宜\n[答案] 买",
        "tier": 1,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      }
    ]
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
    "n_parse_error": 6,
    "n_buy_mapped": 78593,
    "n_unmapped_buy": 7,
    "parse_rate": 0.9999236641221374,
    "questions_per_person_values": [
      40
    ],
    "unique_question_ids_per_person_values": [
      40
    ],
    "all_40_questions": true
  },
  "tail_jsonl_parse_errors": 0,
  "tail_issue_details": {
    "n_parse_error": 6,
    "parse_errors": [
      {
        "subject_id": "1826",
        "question_id": "QID9_9",
        "parse_error": "missing answer for QID9_9",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_9"
      },
      {
        "subject_id": "1694",
        "question_id": "QID9_9",
        "parse_error": "missing answer for QID9_9",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_9"
      },
      {
        "subject_id": "1205",
        "question_id": "QID9_15",
        "parse_error": "missing answer for QID9_15",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_15"
      },
      {
        "subject_id": "962",
        "question_id": "QID9_23",
        "parse_error": "missing answer for QID9_23",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_23"
      },
      {
        "subject_id": "925",
        "question_id": "QID9_33",
        "parse_error": "missing answer for QID9_33",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_33"
      },
      {
        "subject_id": "331",
        "question_id": "QID9_23",
        "parse_error": "missing answer for QID9_23",
        "buy": null,
        "unmapped_reason": "missing answer for QID9_23"
      }
    ],
    "parse_error_subjects": [
      "331",
      "925",
      "962",
      "1205",
      "1694",
      "1826"
    ],
    "n_unmapped_buy": 7,
    "unmapped_buy": [
      {
        "subject_id": "1826",
        "question_id": "QID9_9",
        "buy": null,
        "parse_error": "missing answer for QID9_9",
        "unmapped_reason": "missing answer for QID9_9",
        "answer": "",
        "tier": 6,
        "price": "35.00",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1694",
        "question_id": "QID9_9",
        "buy": null,
        "parse_error": "missing answer for QID9_9",
        "unmapped_reason": "missing answer for QID9_9",
        "answer": "",
        "tier": 4,
        "price": "5.18",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1205",
        "question_id": "QID9_15",
        "buy": null,
        "parse_error": "missing answer for QID9_15",
        "unmapped_reason": "missing answer for QID9_15",
        "answer": "",
        "tier": 4,
        "price": "10.59",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "962",
        "question_id": "QID9_23",
        "buy": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 3,
        "price": "4.96",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "925",
        "question_id": "QID9_33",
        "buy": null,
        "parse_error": "missing answer for QID9_33",
        "unmapped_reason": "missing answer for QID9_33",
        "answer": "",
        "tier": 10,
        "price": "12.96",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "762",
        "question_id": "QID9_22",
        "buy": null,
        "parse_error": null,
        "unmapped_reason": "unmapped dual-path fields: answer",
        "answer": "[需求] 1. 家里没养猫\n[价格] 3. 价格挺便宜\n[答案] 不微",
        "tier": 4,
        "price": "0.70",
        "table_agree": null,
        "table_choice": "B",
        "table_prob": 25
      },
      {
        "subject_id": "331",
        "question_id": "QID9_23",
        "buy": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 0,
        "price": "0.00",
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      }
    ],
    "unmapped_buy_subjects": [
      "331",
      "762",
      "925",
      "962",
      "1205",
      "1694",
      "1826"
    ],
    "n_unmapped_need": 7,
    "unmapped_need": [
      {
        "subject_id": "1943",
        "question_id": "QID9_29",
        "buy": 1,
        "need_intensity": null,
        "price_intensity": 4,
        "parse_error": null,
        "unmapped_reason": "unmapped dual-path fields: need",
        "answer": "[num] 1. 不爱喝淡啤\n[价格] 4. 超级便宜\n[答案] 买",
        "tier": 1,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1826",
        "question_id": "QID9_9",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_9",
        "unmapped_reason": "missing answer for QID9_9",
        "answer": "",
        "tier": 6,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1694",
        "question_id": "QID9_9",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_9",
        "unmapped_reason": "missing answer for QID9_9",
        "answer": "",
        "tier": 4,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "1205",
        "question_id": "QID9_15",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_15",
        "unmapped_reason": "missing answer for QID9_15",
        "answer": "",
        "tier": 4,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "962",
        "question_id": "QID9_23",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 3,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "925",
        "question_id": "QID9_33",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_33",
        "unmapped_reason": "missing answer for QID9_33",
        "answer": "",
        "tier": 10,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      },
      {
        "subject_id": "331",
        "question_id": "QID9_23",
        "buy": null,
        "need_intensity": null,
        "price_intensity": null,
        "parse_error": "missing answer for QID9_23",
        "unmapped_reason": "missing answer for QID9_23",
        "answer": "",
        "tier": 0,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      }
    ],
    "n_unmapped_need_mapped_buy": 1,
    "unmapped_need_mapped_buy": [
      {
        "subject_id": "1943",
        "question_id": "QID9_29",
        "buy": 1,
        "need_intensity": null,
        "price_intensity": 4,
        "parse_error": null,
        "unmapped_reason": "unmapped dual-path fields: need",
        "answer": "[num] 1. 不爱喝淡啤\n[价格] 4. 超级便宜\n[答案] 买",
        "tier": 1,
        "table_agree": null,
        "table_choice": null,
        "table_prob": null
      }
    ]
  },
  "front_manifest": {
    "arm": "dual-path-table-P0-oos1965",
    "dataset": "twin2k_500",
    "model": "gemini-3.5-flash",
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
    "gemini_front_jsonl_parse_errors": 0,
    "gemini_front_model_parse_errors": 7,
    "gemini_front_unmapped_buy": 8,
    "gemini_front_unmapped_need": 8,
    "gemini_front_unmapped_need_mapped_buy": 1,
    "ols_need_on_x_skips_unmapped_need": true,
    "official_function_files_unchanged": true,
    "tail_sanity_ok": true
  },
  "cache_shared": {
    "path": "/Users/shaneson/Github/BenchMarkForSimulation-dual-path/outputs/simulate/cache/gemini-3.5-flash__dual-path-P0-oos1965/twin2k_500",
    "exists": true,
    "n_files": 1960
  }
}

## 解析与守表

gemini-3.5-flash 的 P0-oos1965 在 1965 人 × 40 题上得到 78592/78600 已映射（解析率 99.9898%），未映射 8 行，parse_error 7 行。与 U < π 规则一致 78589/78600（rate_all=0.9998600508905853；table_agree 为 None 9 行），不一致 2 行。不一致方向：模型买、规则应为不买 0 行；模型不买、规则应为买 2 行。免费档且 table_agree/table_choice/table_prob 为 None 的行有 2 行，涉及 subject_id=['331', '755']。

## 模型 parse_error 与未映射（官方 front）

这些是模型 `[答案]` 解析失败或无法映射到买/不买，不是 JSONL 本身解析失败。官方 front 的 JSONL 解析错误为 0。parse_error 行 7：[{'subject_id': '331', 'question_id': 'QID9_23', 'parse_error': 'missing answer for QID9_23', 'buy': None, 'unmapped_reason': 'missing answer for QID9_23'}, {'subject_id': '449', 'question_id': 'QID9_40', 'parse_error': 'missing answer for QID9_40', 'buy': None, 'unmapped_reason': 'missing answer for QID9_40'}, {'subject_id': '755', 'question_id': 'QID9_27', 'parse_error': 'missing answer for QID9_27', 'buy': None, 'unmapped_reason': 'missing answer for QID9_27'}, {'subject_id': '925', 'question_id': 'QID9_33', 'parse_error': 'missing answer for QID9_33', 'buy': None, 'unmapped_reason': 'missing answer for QID9_33'}, {'subject_id': '962', 'question_id': 'QID9_23', 'parse_error': 'missing answer for QID9_23', 'buy': None, 'unmapped_reason': 'missing answer for QID9_23'}, {'subject_id': '1205', 'question_id': 'QID9_15', 'parse_error': 'missing answer for QID9_15', 'buy': None, 'unmapped_reason': 'missing answer for QID9_15'}, {'subject_id': '1826', 'question_id': 'QID9_9', 'parse_error': 'missing answer for QID9_9', 'buy': None, 'unmapped_reason': 'missing answer for QID9_9'}]。buy 未映射到 0/1 的行共 8：[{'subject_id': '331', 'question_id': 'QID9_23', 'buy': None, 'parse_error': 'missing answer for QID9_23', 'unmapped_reason': 'missing answer for QID9_23', 'answer': '', 'tier': 0, 'price': '0.00', 'table_agree': None, 'table_choice': None, 'table_prob': None}, {'subject_id': '449', 'question_id': 'QID9_40', 'buy': None, 'parse_error': 'missing answer for QID9_40', 'unmapped_reason': 'missing answer for QID9_40', 'answer': '', 'tier': 1, 'price': '1.30', 'table_agree': None, 'table_choice': None, 'table_prob': None}, {'subject_id': '755', 'question_id': 'QID9_27', 'buy': None, 'parse_error': 'missing answer for QID9_27', 'unmapped_reason': 'missing answer for QID9_27', 'answer': '', 'tier': 0, 'price': '0.00', 'table_agree': None, 'table_choice': None, 'table_prob': None}, {'subject_id': '762', 'question_id': 'QID9_22', 'buy': None, 'parse_error': None, 'unmapped_reason': 'unmapped dual-path fields: answer', 'answer': '[需求] 1. 家里没养猫\n[价格] 3. 价格挺便宜\n[答案] 不微', 'tier': 4, 'price': '0.70', 'table_agree': None, 'table_choice': 'B', 'table_prob': 25}, {'subject_id': '925', 'question_id': 'QID9_33', 'buy': None, 'parse_error': 'missing answer for QID9_33', 'unmapped_reason': 'missing answer for QID9_33', 'answer': '', 'tier': 10, 'price': '12.96', 'table_agree': None, 'table_choice': None, 'table_prob': None}, {'subject_id': '962', 'question_id': 'QID9_23', 'buy': None, 'parse_error': 'missing answer for QID9_23', 'unmapped_reason': 'missing answer for QID9_23', 'answer': '', 'tier': 3, 'price': '4.96', 'table_agree': None, 'table_choice': None, 'table_prob': None}, {'subject_id': '1205', 'question_id': 'QID9_15', 'buy': None, 'parse_error': 'missing answer for QID9_15', 'unmapped_reason': 'missing answer for QID9_15', 'answer': '', 'tier': 4, 'price': '10.59', 'table_agree': None, 'table_choice': None, 'table_prob': None}, {'subject_id': '1826', 'question_id': 'QID9_9', 'buy': None, 'parse_error': 'missing answer for QID9_9', 'unmapped_reason': 'missing answer for QID9_9', 'answer': '', 'tier': 6, 'price': '35.00', 'table_agree': None, 'table_choice': None, 'table_prob': None}]。另有 1 行 buy 已映射但 need_intensity 不在 {0,1,2,3,4}：[{'subject_id': '1943', 'question_id': 'QID9_29', 'buy': 1, 'need_intensity': None, 'price_intensity': 4, 'parse_error': None, 'unmapped_reason': 'unmapped dual-path fields: need', 'answer': '[num] 1. 不爱喝淡啤\n[价格] 4. 超级便宜\n[答案] 买', 'tier': 1, 'table_agree': None, 'table_choice': None, 'table_prob': None}]。这类行计入官方购买率和 official_six_metrics（buy 已映射）；N 分布（need_counts）和 need_intensity ~ tier 回归只用 need 在 {0,1,2,3,4} 的行，与 M0/T0 main() 及 need_counts 的既有规则一致。官方函数文件未被修改；本脚本只给 official.ols_need_on_x 加了同一层过滤。official_six_metrics 把 parse_error 记入 n_parse_error_pairs，把无法编码的答案记入 n_unmapped_model；这两类行仍留在 individual accuracy 的分母里（计为未配对正确），但会让该人在 complete-subject 政策下被排除出 Pearson / Spearman / Glass Δ / SD ratio。wave4 完整人数 1957/1965，不完整 8，n_parse_error_pairs=7，n_unmapped_model=1，n_scorable_pairs=78600。官方购买率 p(0)/p(100)/p(200) 只用已映射的模型 buy，不含未映射答案；buy 已映射但 need 未映射的行仍计入购买率。

## 官方原始购买率与斜率（P0-oos1965，模型 buy）

官方原始购买率（已映射、用模型 `buy`，全精度）：p(0)=0.8076115852805373 (5772/7147), p(100)=0.3511397007411551 (2511/7151), p(200)=0.20329594239025064 (1468/7221)。显示用三位百分数：p(0)=80.761%，p(100)=35.114%，p(200)=20.330%。拟合 α=0.89942177945934（se 0.014233081644025874），β=-0.013255306846109144（se 0.00013216644140916835），拟合购买率 0.7108306636340719 / 0.3950558708533258 / 0.1478405171585186。|β| / |β_human| = 0.892012573762392，其中官方 β_human=-0.01486。

这 1965 人 wave4/outcomes 真人原始购买率（全精度）：p(0)=0.809903483004616 (5790/7149), p(100)=0.40344007831072576 (2885/7151), p(200)=0.18526723899196898 (1338/7222)。与模型 `[答案]` 逐题一致 48761/78592（0.6204321050488599）。这是样本外对照。

同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：p(0)=0.8045880542733249 (5752/7149), p(100)=0.39924486085862115 (2855/7151), p(200)=0.1728053170866796 (1248/7222)。与模型逐题一致 48926/78592（0.6225315553745928）。

若改用完全守表的 `table_choice` 作为购买（不是官方口径）：p(0)=0.8076115852805373 (5772/7147), p(100)=0.3511397007411551 (2511/7151), p(200)=0.20329594239025064 (1468/7221)。已映射各题 π 的均值（期望购买率）为 0.40808285936048655（n=78591）；免费档为 0.8115838813488178（n=7147），付费档为 0.3677180728962544（n=71444）。

## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）

matched_mean_tvd=0.03329744576949125
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.6203689567430025 (48761/78600)
individual_accuracy_macro=0.6203689567430026
cross_person_pearson=0.16220057919395853
cross_person_spearman=0.17367982518365088
glass_delta=-0.1929951056987442
sd_ratio=0.45546840167245545
n_complete=1957, n_incomplete=8, n_scorable=78600, n_correct=48761, n_unmapped_model=1

对照用户解读框架（非官方口径，仅一句）：P0-oos1965 / wave4 的准确率约 0.620，Pearson=0.162 偏低，SD ratio=0.455 小于 1，Glass Δ=-0.193；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）

matched_mean_tvd=0.023118940137996362
matched_mean_top1_acc=1.0
individual_accuracy_micro=0.6224681933842239 (48926/78600)
individual_accuracy_macro=0.622468193384224
cross_person_pearson=0.16226360683436042
cross_person_spearman=0.16518642998263208
glass_delta=-0.13088294988143653
sd_ratio=0.4649232684415188
n_complete=1957, n_incomplete=8, n_scorable=78600, n_correct=48926, n_unmapped_model=1

对照用户解读框架（非官方口径，仅一句）：P0-oos1965 / wave3（非默认） 的准确率约 0.622，Pearson=0.162 偏低，SD ratio=0.465 小于 1，Glass Δ=-0.131；更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，而不是「人群排序和幅度都像」。

## 需求分档与价格泄漏

P0-oos1965 的 N 分布（0–4）为 4650/9054/19499/30435/14954，均值 2.5342655741042344，众数是 3。需求对档位（tier）的斜率是 -0.0416218312747423（cluster-robust se 0.0012786653467355537）。


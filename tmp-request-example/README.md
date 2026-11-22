# Dual-path experiment artifacts

Official stats scripts, frozen sample lists, and evaluation reports for the Twin2K dual-path pricing arms live here.

Raw `responses.jsonl` files, simulation caches, and parquet triplets stay out of Git (`outputs/`, `*.jsonl`, `*.parquet`). Each report's provenance file records the sha256 of the official response file that produced it.

## Official reports in this directory

- T0: deepseek-flash, locked in-sample 93
- P0 deepseek-flash: in-sample 93, oos100, leftover oos1865, and combined oos1965
- P0 gemini-3.8-flash: in-sample 93 and official oos1965
- P0 gemini-3.5-flash: in-sample 93 and official oos1965

The default official table is wave 4. Wave 3 figures in the same reports are not the default.

## Not included

- Official M0 report tables were not present in this worktree when these files were committed; `dual_path_m0_stats.py` is included
- T2 was not run
- Official P0 for deepseek-v4-flash was cancelled mid in-sample 93, with no official responses or reports
- Later official P0 models were not started

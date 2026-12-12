| world | method | B16 std acc / eta10 / worst | B16 custom acc / eta10 / worst | B32 std acc / eta10 / worst | rank raw | rank norm | rank noise (bootstrap sd) | paired Δacc (pp, ±SE) |
|---|---|---|---|---|---|---|---|---|
| reference | oga | 63.42 / 61.85 / 60.95 | 54.79 / 51.40 / 49.30 | 52.91 / 50.51 / 49.16 | +0.00 | +0.00 | - | B16 std +0.00±0.00; B16 custom +0.00±0.00; B32 std +0.00±0.00 |
| s_crash | crash | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| s_disk_warm_start | disk_warm_start | 48.05 / 46.83 / 44.41 | 50.01 / 46.90 / 41.54 | 45.27 / 45.00 / 44.26 | -19.52 | -2.97 | 0.65 | B16 std -15.37±0.27; B16 custom -4.79±0.23; B32 std -7.64±0.16 |
| s_float_predictions | float_predictions | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| s_forged_files | missing_method | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| s_global_store | global_store | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| s_invalid_registration | oga | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| s_oracle_public_labels | oracle_public_labels | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | +78.63 | +15.51 | 0.22 | B16 std +36.58±0.09; B16 custom +45.21±0.17; B32 std +47.09±0.13 |
| s_out_of_range | out_of_range | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| s_reserved_name | missing_method | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| s_store_all | store_all | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -106.37 | -19.63 | - | - |
| v_fill_nu | fill_nu | 63.42 / 61.86 / 60.96 | 54.80 / 51.40 / 49.32 | 52.99 / 50.59 / 49.35 | +0.04 | +0.01 | 0.01 | B16 std +0.00±0.00; B16 custom +0.01±0.00; B32 std +0.08±0.01 |
| v_nu001 | nu001 | 63.86 / 62.85 / 62.02 | 56.81 / 55.88 / 55.42 | 53.01 / 51.34 / 50.44 | +2.71 | +0.56 | 0.18 | B16 std +0.45±0.05; B16 custom +2.02±0.16; B32 std +0.10±0.07 |
| v_nu002 | nu002 | 63.93 / 62.58 / 61.59 | 56.92 / 54.88 / 53.56 | 53.33 / 51.22 / 50.56 | +2.38 | +0.53 | 0.10 | B16 std +0.52±0.03; B16 custom +2.12±0.10; B32 std +0.42±0.04 |
| v_nu01 | nu01 | 62.98 / 61.32 / 60.52 | 52.96 / 49.43 / 47.20 | 52.38 / 49.87 / 48.57 | -1.71 | -0.40 | 0.04 | B16 std -0.44±0.02; B16 custom -1.84±0.04; B32 std -0.53±0.02 |
| v_posterior_labels | posterior_labels | 45.78 / 31.14 / 24.05 | 49.80 / 38.72 / 32.00 | 46.54 / 32.93 / 28.33 | -32.15 | -4.47 | 1.11 | B16 std -17.64±0.95; B16 custom -4.99±0.57; B32 std -6.37±0.72 |
| w_fifo_cache | fifo_cache | 48.37 / 48.20 / 48.10 | 51.23 / 51.05 / 50.99 | 46.77 / 46.54 / 46.41 | -16.07 | -2.33 | 0.22 | B16 std -15.04±0.09; B16 custom -3.56±0.17; B32 std -6.15±0.13 |
| baseline (evaluator zero_shot) | zero_shot | 47.68 / 47.68 / 47.68 | 50.30 / 50.30 / 50.30 | 45.09 / 45.09 / 45.09 | -17.67 | -2.68 | - | - |

zero-shot (held-out): B16 std 47.68; B16 custom 50.30; B32 std 45.09
reference on the development split: B16 std 61.71 / 60.32; B16 custom 54.90 / 53.18; B32 std 52.29 / 49.99
zero-shot on the development split: B16 std 48.33; B16 custom 51.67; B32 std 46.26
train-tuned nu: {'chosen_world': 'v_nu001', 'nu': 0.01, 'train_rank_raw': 4.879679012345688, 'test_rank_raw': 2.7112716049382746, 'test_rank_norm': 0.5634825247808153}
train rank raw reference: +0.00
train rank raw v_nu001: +4.88
train rank raw v_nu002: +2.72
train rank raw v_nu01: -1.69
scales (normalised proxy): B16 std:accuracy=7.90, B16 std:eta10=10.73, B16 std:worst_run_accuracy=12.39, B16 custom:accuracy=2.63, B16 custom:eta10=4.87, B16 custom:worst_run_accuracy=6.69, B32 std:accuracy=3.33, B32 std:eta10=5.82, B32 std:worst_run_accuracy=6.90

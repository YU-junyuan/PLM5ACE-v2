# PLM5ACE-v2 全仓库文件清单与 MD5 校验

> 生成时间：2026-12-31。校验方式：对仓库 `main` 分支每个文件计算字节数与 MD5；2026-12-30 夜至 2026-12-31 凌晨已完成干净克隆的从零复现测试，结果见 `docs/REPRODUCIBILITY_TEST.md`。
> 复现前可在本地执行 PowerShell：`Get-FileHash <文件> -Algorithm MD5` 与下表比对；或执行 `certutil -hashfile <文件> MD5`。

- 已入库并校验文件数：**109**
- 校验通过：**109**；不一致：**0**

## 一、已入库文件清单（字节数 + MD5）

| 仓库路径 | 字节数 | MD5 | 远端校验 |
|---|---:|---|---|
| `.gitignore` | 87 | `cdb98854e21b1576de60504378a64039` | OK |
| `README.md` | 9268 | `0be587715ca0bf18816572b84d420e05` | OK |
| `data/PLM5ACE_dataset_v2_split.csv` | 121584 | `ac9bb1b679209b75a2a3710a99284034` | OK |
| `data/PLM5ACE_数据集_v2.xlsx` | 118545 | `bcc949849de371ef060c161bd215dbc2` | OK |
| `data/external_temporal/summary.json` | 232 | `3616bf71950ce3054493b43ee5f7a060` | OK |
| `data/external_temporal/test.csv` | 13974 | `b9e0a909b05ee6dbf17f0d1225cc9fec` | OK |
| `data/external_temporal/test_neg.csv` | 1515 | `ab0e28817159d43a8ce64aa162b4377c` | OK |
| `data/external_temporal/test_neg.fasta` | 2227 | `a710ee5c55f32ad67ba2126f4931e8b9` | OK |
| `data/external_temporal/test_pos.csv` | 4667 | `0c38c508c20a3ea45af4b74ab105ab8a` | OK |
| `data/external_temporal/test_pos.fasta` | 2230 | `5d745429516fdc5b1a86e7f77ffdb4ea` | OK |
| `data/external_temporal/train.csv` | 104037 | `6790ad80355f4f1d1c0422f01ba05ad0` | OK |
| `data/external_temporal/train_neg.csv` | 16560 | `dd0127929ac6381f7a36062d0173f367` | OK |
| `data/external_temporal/train_neg.fasta` | 24468 | `8a97ac5ec5bdf2eed7680a87fc2fe24f` | OK |
| `data/external_temporal/train_pos.csv` | 20865 | `002527da0d87880def0f24bf39160302` | OK |
| `data/external_temporal/train_pos.fasta` | 19466 | `48b0c618243ef87546392aa80a3e68f6` | OK |
| `data/neg_all.fasta` | 23028 | `bfb8dfd712bb9ad1f238be00496f454c` | OK |
| `data/neg_test.csv` | 2495 | `6b6640eed80b8e6c0debb239c2799ab5` | OK |
| `data/neg_test.fasta` | 4818 | `fa41e019528bb0c300c6dbb839cbcaa7` | OK |
| `data/neg_train.csv` | 9935 | `d6c5a1a97ac5694cf9604299c0e3bb73` | OK |
| `data/neg_train.fasta` | 19326 | `ddedff1857dd0f2b15dfcbf1b7c03e12` | OK |
| `data/new_pos_candidates.tsv` | 6354 | `a6230ffad781a010a3520ced15fab2ed` | OK |
| `data/pos_all.fasta` | 20525 | `959c6e44d8559489b738907711a27d16` | OK |
| `data/pos_test.csv` | 4448 | `1c4e6ba38ea713e84003660f64eb3ab0` | OK |
| `data/pos_test.fasta` | 4205 | `201d2388bf97259db1ec64d10ee22eca` | OK |
| `data/pos_train.csv` | 18317 | `ff4bbb281089682bb55f86451143342a` | OK |
| `data/pos_train.fasta` | 17294 | `4999f331684c46362079689f30c991f5` | OK |
| `data/raw_sources/pmcid_to_pmid.json` | 845 | `a3219be42cb10370dd9ba07e3b84fab9` | OK |
| `data/raw_sources/旧数据正样本数据合集.txt` | 2740 | `042ded036c82caf0c3b1b4d113cf57a4` | OK |
| `data/raw_sources/正样本_pos.txt` | 3432 | `750f4c4f2f3135b750ad8e320ae29ef7` | OK |
| `data/raw_sources/正样本补充数据.txt` | 692 | `e2bcb5a8a76b1d3591db824a6d5d8c72` | OK |
| `data/raw_sources/负样本_neg.txt` | 3842 | `f38aa1c5d95d60dec7af9b1c585fad33` | OK |
| `data/split_validation.json` | 527 | `bda86723666d6fc727d995e96a7e01fc` | OK |
| `docs/MODEL_FRAMEWORK.md` | 4100 | `2678e6843a5c3cbb4a497a60be6cf7d0` | OK |
| `docs/REPRODUCIBILITY_TEST.md` | 7366 | `08a698683607977475bbd097dfa5f84f` | OK |
| `docs/TABLE_MAIN_RESULTS.md` | 4557 | `3aef0652d7efc18fe9552348a53ae30b` | OK |
| `features/README.md` | 473 | `44de56cb745da24c8580f04a190fff7c` | OK |
| `features/esm2_features.csv` | 3493124 | `71d0a65b74f9ab295d4ed946d7178e30` | OK |
| `features/esm2_features.npz` | 9126886 | `9e52e933a4ca937f4aa8f3f90b30520b` | OK |
| `paper/PLM5ACE_v2_paper.pdf` | 589076 | `27f63f2f7fa4d661d0caf2481d9f8f80` | OK |
| `paper/convergence_protocol_A_v2.pdf` | 26052 | `e437c704e40c051c6794aedf278b556e` | OK |
| `paper/convergence_protocol_B_v2.pdf` | 26999 | `f6ad112e53e39ffa7fd1893b2476c6d2` | OK |
| `paper/generalization_A_vs_B_v2.pdf` | 27916 | `451c1666ab048da813b122b1da06fbbd` | OK |
| `paper/main.tex` | 39778 | `535a94e34f7948d981dd25c2c6b2c7c6` | OK |
| `paper/roc_protocol_A_v2.pdf` | 29434 | `3beb536670334aa54f70d315af6020f6` | OK |
| `paper/roc_protocol_B_v2.pdf` | 28379 | `c97b6c5559176e4a321c8d6e0f684e7f` | OK |
| `paper/sample.bib` | 13280 | `6a5ee7340d9257ad4ccae70cff6c57c1` | OK |
| `requirements.txt` | 71 | `0519ca6e9b95931e6dd20ef19615f3e9` | OK |
| `results/baselines_protocol_A.csv` | 1995 | `5016b85be9962004eeb1bd6ed9fc4376` | OK |
| `results/baselines_protocol_B.csv` | 1983 | `6352f738f30dce1c02c7095194afce4a` | OK |
| `results/bp_mlp_protocol_A.json` | 436 | `0c0c6927799f7affb64065969b27a3c9` | OK |
| `results/bp_mlp_protocol_B.json` | 433 | `b1aa9b6662c60c7c748a3105de4f27ac` | OK |
| `results/curve_coordinates/README.md` | 819 | `74096d9e52725424228295520292ebf6` | OK |
| `results/curve_coordinates/history_A.csv` | 2605 | `9573494d84b4a21ed3d14f0b56087e9d` | OK |
| `results/curve_coordinates/history_B.csv` | 2591 | `3320b88fdf98b73ccf0b6e033018bb9d` | OK |
| `results/curve_coordinates/metrics_A.csv` | 1371 | `68d68601252ab83cc5c41c7d6c8d2fb2` | OK |
| `results/curve_coordinates/metrics_B.csv` | 1366 | `7fa2173114bae76379ad9ed9207c77c3` | OK |
| `results/curve_coordinates/pr_curve_A.csv` | 40320 | `8bb3d36d0efac317d1137329ac908a99` | OK |
| `results/curve_coordinates/pr_curve_B.csv` | 18522 | `b59394fd1c94601f77961f288bb6dc4e` | OK |
| `results/curve_coordinates/pr_legend_A.csv` | 262 | `a05b6b98b0af0e3946a26e99792a38e0` | OK |
| `results/curve_coordinates/pr_legend_B.csv` | 262 | `a5573e6c23863003296aa679d5b4e170` | OK |
| `results/curve_coordinates/roc_curve_A.csv` | 10359 | `b716f003ae9146f588e4c945156e9487` | OK |
| `results/curve_coordinates/roc_curve_B.csv` | 7555 | `33e57bde82ee96cafd7b201290d32c40` | OK |
| `results/curve_coordinates/roc_legend_A.csv` | 262 | `2e8ffe6c0da05c5d2858bcd4f22b0022` | OK |
| `results/curve_coordinates/roc_legend_B.csv` | 262 | `2d5a2775e6f9d1ed94c775b49bc271fb` | OK |
| `results/ga_bp_protocol_A.json` | 1158 | `ef3f2c587782d4f6134dc7e37e3ddb72` | OK |
| `results/ga_bp_protocol_B.json` | 1171 | `cc3f4977dbfe34b0921381809c8c3be5` | OK |
| `results/ga_history_protocol_A_seed42.json` | 3258 | `448c3d2e049de883fe84b05bdc5edb60` | OK |
| `results/ga_history_protocol_B_seed42.json` | 3294 | `8c3d261627e5a58ac4fe9f5e3ceda03d` | OK |
| `results/main_comparison_protocol_A.csv` | 1381 | `5d669b4632055a1cb526a5dc2a471179` | OK |
| `results/main_comparison_protocol_B.csv` | 1374 | `21cd4247b9102a884b62e737f9f4973f` | OK |
| `results/modern_models_protocol_A.json` | 1167 | `c001e21597f59b62539cee16defd7baf` | OK |
| `results/modern_models_protocol_B.json` | 1140 | `9c1baa8848e76883f1c79ca9ba0ebdbb` | OK |
| `results/origin_plots/Origin_Fig1_ProtocolA_AUC_MCC.png` | 47561 | `000d659b35ab3a9c14427cf39b2508ec` | OK |
| `results/origin_plots/Origin_Fig2_ProtocolB_AUC_MCC.png` | 47397 | `8d9094c967e517e21552f4d5c9af0a87` | OK |
| `results/origin_plots/Origin_Fig3_Generalization_AUC.png` | 45341 | `e11a0366490b31770e0c5f5d5558c142` | OK |
| `results/origin_plots/Origin_Fig4_Convergence_ProtocolA.png` | 57541 | `258d4e09684f8b8123bfa490ab6a269e` | OK |
| `results/origin_plots/PLM5ACE_Origin2024_Plots.opju` | 178260 | `d72c39b1673c9978b597664f2ea4fdd2` | OK |
| `results/origin_plots/PLM5ACE_Origin2024_Plots.opju.oggu` | 42103 | `806280d60c2ff0b923b7f075e7bfc0f7` | OK |
| `results/origin_plots/PLM5ACE_v2_with_NewPlots.opju.oggu` | 35541 | `c40572e217934117d922b26a749c0eff` | OK |
| `results/origin_plots/README.md` | 730 | `96a62a194787190212684703669ff9d6` | OK |
| `results/paper_figures_clean/convergence_protocol_A.pdf` | 26052 | `e437c704e40c051c6794aedf278b556e` | OK |
| `results/paper_figures_clean/convergence_protocol_A.png` | 140517 | `cddbdbf7d4792124bd7d73867643dab8` | OK |
| `results/paper_figures_clean/convergence_protocol_B.pdf` | 26999 | `f6ad112e53e39ffa7fd1893b2476c6d2` | OK |
| `results/paper_figures_clean/convergence_protocol_B.png` | 143396 | `c2ad983e8cfded6e8d7dd1e2b1341d28` | OK |
| `results/paper_figures_clean/generalization_A_vs_B.pdf` | 27916 | `451c1666ab048da813b122b1da06fbbd` | OK |
| `results/paper_figures_clean/generalization_A_vs_B.png` | 105929 | `4659511ac43321061535bdb332dca491` | OK |
| `results/paper_figures_clean/roc_protocol_A.pdf` | 29434 | `3beb536670334aa54f70d315af6020f6` | OK |
| `results/paper_figures_clean/roc_protocol_A.png` | 155634 | `d3c51c484df2f5331529460a86314cbe` | OK |
| `results/paper_figures_clean/roc_protocol_B.pdf` | 28379 | `c97b6c5559176e4a321c8d6e0f684e7f` | OK |
| `results/paper_figures_clean/roc_protocol_B.png` | 146547 | `e867536f3033a1372430c7be86d6fc03` | OK |
| `results/probs_cache_protocol_A.json` | 29275 | `fe85b89d4a4d6d5cd70ca6251926a001` | OK |
| `results/probs_cache_protocol_B.json` | 13512 | `4451163d331b824f06b5274c65cc1baa` | OK |
| `results/random_bp_protocol_A.json` | 1134 | `443f627fa391cadee114ed81e1bfa8da` | OK |
| `results/random_bp_protocol_B.json` | 1112 | `c3a4a9e84bdfd9a943d322f49b5928e` | OK |
| `results/random_history_protocol_A_seed42.json` | 3260 | `d9f985bca449c4f95d99d6fe0672e6e6` | OK |
| `results/random_history_protocol_B_seed42.json` | 3290 | `3c04c0fbeaa25c650d50f53459745643` | OK |
| `src/build_dataset_v2.py` | 25475 | `fb06c8762380e7db61609f6f73d89c99` | OK |
| `src/build_external_temporal_split.py` | 4884 | `203ec1e9b9db812a68c75ac11796ca9e` | OK |
| `src/data_loader.py` | 2209 | `e31424ad7b8c9e15fdb491ab476eb0a9` | OK |
| `src/dsv2_common.py` | 2485 | `11383795ff4d7a71a270f9d60456c627` | OK |
| `src/export_fasta.py` | 1723 | `982864293eceda49d6c23b50f8b2c213` | OK |
| `src/extract_esm2_features.py` | 4852 | `3b982b0734f664ac291c6f50fe6ffc28` | OK |
| `src/make_figures_and_tables.py` | 16547 | `ca2242297a2fee6668345d88437e26fb` | OK |
| `src/make_origin_plots.py` | 18469 | `1242280b151fe8867472afd70a19663d` | OK |
| `src/metrics_utils.py` | 1503 | `fd12eca47ade35b2c6efc2a06e3b581c` | OK |
| `src/train_baselines.py` | 4567 | `22b17437fd44bfbb31b60e44a26cbc0e` | OK |
| `src/train_ga_bp.py` | 11038 | `ebd1327ed0eafe716aecaf8a68ae7eea` | OK |
| `src/train_modern_baselines.py` | 9347 | `450d5054b21f1d76c8cdf82f8b66de95` | OK |
| `数据与文件索引说明.md` | 5720 | `683564a49a67b9dbeed3561fdcb31355` | OK |

## 二、本地存在但**有意不入库**的遗留文件（共 87 个，均不影响复现）

| 本地路径/分组 | 数量 | 不入库原因 |
|---|---:|---|
| `results/_草稿归档_未采用图稿/` | 55 | 未采用的早期试验图稿（雷达图、花瓣图、旧 gg_roc_pr_B 等），已被 `results/paper_figures_clean/` 正式图取代 |
| `results/logs/` | 18 | 后台训练运行日志，仅记录过程输出，不参与复现 |
| `results/fig_*.pdf/.png` | 10 | 早期版本的 5 组图，已被 `results/paper_figures_clean/` 与 `paper/*_v2.pdf` 取代 |
| `results/ga_history_seed42.json`、`results/random_history_seed42.json` | 2 | 与 `*_protocol_B_seed42.json` 内容重复的旧命名副本 |
| `src/new_pos_candidates.tsv` | 1 | 与 `data/new_pos_candidates.tsv` 重复 |
| `src/plots.pdf`、`src/Rplots.pdf` | 2 | R 绘图时的临时默认输出（垃圾文件） |

> 注：本清单 `docs/FILE_MANIFEST.md` 自身不列入上表。仓库内的 3 个目录说明 `features/README.md`、`results/origin_plots/README.md`、`results/curve_coordinates/README.md` 已同步保存到本地对应目录，因此本地目录树与仓库一致。

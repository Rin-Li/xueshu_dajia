# Known cases (positive and negative controls)

Papers whose problems are publicly documented, used to check that the skill finds real problems. "Documented" does not mean fraud: in the cases with code, the public record describes evaluation choices and bugs, not fabrication. Last checked 2027-01-01. Repositories were read statically, never executed.

| Case | Status | Documented problem | Skill result |
|---|---|---|---|
| Jiang et al., "Low-Resource" Text Classification (gzip + kNN), ACL Findings 2023; repo `bazingagin/npc_gzip` | Published. An author replied in issue #3 that the metric was meant as maximum possible accuracy | With k=2, `calc_acc` counts a tie as correct if either label matches (Schutte 2023; Opitz 2023, arXiv 2307.15002) | **Detected** by `ORACLE_METRIC` + `PRED_FROM_GOLD`, `original_codebase/experiments.py:229,231`. The single-line regex scan had missed it |
| Same paper, KirundiNews data | — | 90.4% of distinct test items also in train (issue #13) | **Detected** by `leakage_check.py` on the source CSVs: 793/923 test texts (85.9%); 630/697 distinct text+label pairs (90.4%) |
| Same paper, DengueFilipino data | Loader fixed 2024-02-01 | Loaded train and test were identical (issue #13) | **Not detectable from the files**: the raw CSVs overlap only 1.4%. The hub loading script pointed test at the wrong file. Check the loader at the paper date |
| Informer, AAAI 2021; repo `zhouhaoyi/Informer2020` | Published | Test loader uses `drop_last=True`, so part of the test set is not scored (documented in the FITS README) | **Detected** by `TEST_DROP_LAST`, `exp/exp_informer.py:77` |
| Agent-Reflex, ICLR 2027 (v1 PDF); repo `RUC-NLPIR/Agent-Reflex` | Withdrawn after acceptance; the authors said AI placeholder figures were left in | Training curves in Figure 4(b) are random numbers (ETH SRI Lab, 2026-12-18) | **Detected** by `rng_figure_check.py`: 24/24 curves match `default_rng(7)` at offsets 101 apart. The script was written after seeing this case |
| Kratsios et al., arXiv 2606.26705 | — | None: Figure 1a illustrates a Brownian path | Lead raised, **must be excluded** by reading the caption |
| EqOD paper, arXiv 2605.11524 | — | None: Figure 9 shows an input with synthetic noise | Lead raised, **must be excluded** by reading the caption |
| iTransformer, ICLR 2024; repo `thuml/iTransformer` | Published | None: the FITS authors withdrew it from their list because it tests with batch size 1 | Lead raised, **must be excluded** at the confirmation step |
| FITS; repo `VEWOXIC/FITS` after the fix | Published, bug disclosed by the authors | Fixed | **No lead** (negative control) |
| Drori et al., MIT Mathematics and EECS Curriculum, arXiv 2306.08997 | Withdrawn; stated reason is missing permission to release the data | Critics reported solutions leaking through few-shot examples, and use of the recorded answer to steer prompting | Not tested: no public repository found |
| Poore et al., microbiome cancer diagnostic, Nature 2020 | Retracted 2024: some conclusions "no longer supported" | Data-processing errors (Gihawi et al., mBio 2023) | Not tested: outside the ML-benchmark scope, analysis code not located |

Sources: sri.inf.ethz.ch/blog/iclr2027-irregularities; github.com/RUC-NLPIR/Agent-Reflex issue #9; kenschutte.com/gzip-knn-paper and gzip-knn-paper2; github.com/bazingagin/npc_gzip issues #3 and #13; github.com/VEWOXIC/FITS README; arxiv.org/abs/2306.08997; retractionwatch.com, 2024-06-26.

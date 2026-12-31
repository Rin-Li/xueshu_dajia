# xueshu_dajia · ML paper integrity audit skill

An agent skill that screens machine-learning papers on four surfaces: **reported numbers, arXiv version history, code, and research practice**. It writes a report in the user's language.

Findings are leads that need the authors' explanation, not findings of misconduct. Every finding states its location, evidence and the strongest benign explanation.

## Install

Copy `ml-paper-integrity-audit/` into your agent's skills directory.

Requirements: Python 3.10+ (standard library only, except `rng_figure_check.py` and `curve_match.py`, which need `numpy` and `pymupdf`, and `cross_paper_check.py`, which needs `pymupdf`), `git`, and `pdftotext` (macOS: `brew install poppler`).

Then ask, for example: `Audit this paper: <PDF path or arXiv ID>`

## Checks

| Script | What it checks |
|---|---|
| `claims_check.py` | Accuracy granularity (GRIM / GRIMMER), the same result reported differently, wrong stated differences, impossible SDs, differences within noise, padded zeros |
| `formula_check.py` | Recomputes p-values, correlation CIs, McNemar, average columns, bolded best cells, ratios and percentages, subset relations, training compute, parameter counts |
| `rng_figure_check.py` | Whether plotted curves or scatter points are seeded random numbers (vector figures only) |
| `curve_match.py` | Curves that are rescaled or shifted copies of other curves, inside a paper or across papers |
| `cross_paper_check.py` | Result rows and images shared between papers; rows derived from other rows by an offset |
| `baseline_check.py` | Baseline numbers vs the baselines' own papers, and whether the changes all favour the proposed method |
| `arxiv_versions.py` | Numbers that changed between arXiv versions |
| `repo_scan.py` | Test-set leakage, scoring against the gold label, dropped failed items, hard-coded results, seed search, suspicious or malicious code, git timeline |
| `leakage_check.py` | Exact and near-duplicate train/test items, group leakage, test items inside prompts |
| `config_dump.py` | Paper hyperparameter table vs code, row by row |
| `paper_prep.py` `find_repo.py` `xlsx_rows.py` | Extract the paper text, find the code repository, read Excel files |

Paper repositories are only read, never executed by default.

## Results on known cases

| Case | Publicly documented problem | Result |
|---|---|---|
| gzip + kNN text classification (ACL Findings 2023) | A tie counts as correct if either label matches, inflating accuracy | Detected |
| Same paper, KirundiNews | 90.4% of test items duplicated in train | Detected |
| Same paper, DengueFilipino | Loader pointed test at train | Not detectable from the data files; check the loader |
| Agent-Reflex (ICLR 2027, withdrawn) | Training curves are random numbers | Detected |
| Informer (AAAI 2021) | Test loader drops the last batch | Detected |
| iTransformer (ICLR 2024) | None (test batch size 1, unaffected) | Lead raised, must be excluded by hand |
| FITS (after fix) | None | No false positive |

The gzip and Agent-Reflex rules were added after studying those cases, so this table is a regression test, not an independent accuracy estimate. Sources and details: [known_cases.md](ml-paper-integrity-audit/references/known_cases.md).

## Held-out validation

Each check was frozen and then run blind on proven cases that no design step had seen; labels were opened only after the run. Figures: 41 flagged ICLR 2022–2026 submissions (ETH SRI Lab data). Code: SciCoQA real discrepancies. Maths: arXiv papers whose authors later corrected a named proof or method.

| Category | Result |
|---|---|
| Synthetic curves from random numbers | 19 of 32 assessable papers detected at or near the labelled page |
| Copied and rescaled curves | 4 of 4 detected where the source paper was available |
| Code differing from the paper (SciCoQA, 9 repositories) | 6 of 9 labelled discrepancies found |
| Errors in the paper's own maths (arXiv corrections, 6 papers) | 6 of 6 corrected errors found |
| Negative control (46 papers of one lab) | 0 cross-paper curve matches; every random-number lead benign on reading |

Method, misses and limits: [validation.md](ml-paper-integrity-audit/references/validation.md).

## Limitations

- Regex and syntax-tree hits are leads; the code must be read to confirm them.
- Errors that only show up when code runs are missed. Finding nothing does not mean the results are verified.
- No biomedical image forensics.

## Tests

```bash
python3 ml-paper-integrity-audit/tests/test_skill.py
```

Third-party code notices: [THIRD_PARTY_NOTICES.md](ml-paper-integrity-audit/THIRD_PARTY_NOTICES.md).

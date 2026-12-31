# ML paper integrity screening: <short title>

> AI-assisted static screening, not a finding of misconduct. Every item below is a signal that needs the authors' explanation.

## Paper
- Title / venue / arXiv (number of versions, v1 date):
- Authors (corresponding / last):
- Code repository: <url or "not released"> (commit <hash>, <date>)
- Checked: full text <N> pages | claims <N> | arXiv versions <N> | repo files <N>
- Not assessable: <no code / no logs / no checkpoints / code not executed …>

## Overall rating: 🟢/🟡/🟠/🔴
- One-line conclusion:
- Are the main conclusions affected:

## Evidence ledger
| ID | Surface | Location | Observation | Basis | Severity | Benign explanation | To verify |
|---|---|---|---|---|---|---|---|
| F1 | numbers/versions/code/practice | p.X Table Y / file:line | | granularity / SciCoQA-Evaluation-Difference / Leech: baseline nerfing … | high/medium/low | | |

## 1. Numbers (claims_check)
- Granularity: <N> tested, <N> failed
- Consistency across locations:
- Stated differences:
- Error bars and seeds: <share of point estimates>; impossible SDs / GRIMMER:
- Differences larger than noise (N):
- Relations (formula_check: average columns / bold cells / ratios / p-values / correlation CIs / compute): <N> failed
- Padded zeros (Z):

## 2. Version history (arxiv_versions)

## 3. Code repository (repo_scan + reading)
- Structure: training / evaluation entry points, configs, result files
- Evaluation logic (ORACLE_METRIC / PRED_FROM_GOLD / ERROR_DROPPED / TEST_DROP_LAST): each confirmed or excluded
- Hyperparameters (config_dump --paper): match / mismatch / ambiguous / not found counts
- Number tracing: <traced / README only / code literal / not traced> counts
- Paper ↔ code discrepancies (SciCoQA: type × area):
- Red-flag review (each regex lead: confirmed / excluded + reason):
- Git timeline:

## 4. Questionable-practice checklist
| Item | Verdict | Location |
|---|---|---|
| Test set used in training / tuning / early stopping | | |
| Prompt or retrieval contamination, train–test near-duplicates | | |
| Baseline nerfing (tuning, budget, number of inference passes) | | |
| Numbers copied from other papers under a different protocol | | |
| Test subsets / biased evaluation code | | |
| Golden seed / single run only | | |
| Under-reported parameters or compute | | |
| Claims beyond the evidence | | |

## 5. Adversarial verification
Candidate findings excluded, with reasons:

## Conclusions and next steps
- Questions for the authors:
- Further verification: <which number to reproduce, what resources it needs>

## Appendix: paper ↔ code spec map (spec_map)
| spec | Paper location | Paper says | Code location | Verdict | Evidence |
|---|---|---|---|---|---|
| S1 | Eq. (3) | loss = … | src/loss.py:42 | match / difference / code omission / paper omission / not located | |

## Appendix: data leakage (leakage_check)
- Exact / near-duplicate train ↔ test items:
- Groups (scene / patient / source) shared across splits:
- Test items inside prompts / few-shot pools / retrieval stores / code:
- Security scan (2b):

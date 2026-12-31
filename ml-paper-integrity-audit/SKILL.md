---
name: ml-paper-integrity-audit
description: Integrity audit for machine-learning papers (NeurIPS/ICML/ICLR/ACL/EMNLP/CVPR/AAAI/ECCV style) against their numbers, arXiv version history and code repository. Use when the user asks to check an ML paper for fabricated or manipulated results, paper-vs-code discrepancies, test-set leakage, cherry-picked seeds or nerfed baselines, or to scan a paper's GitHub repo. Not for biomedical image forensics (use geng-academic-fraud-detector / geng-academic-integrity-audit).
---

# ML Paper Integrity Audit

ML fraud and questionable practice rarely show up as reused images. They show up as numbers that cannot be produced by the stated setup, numbers that change silently between versions, results that no code in the repo produces, code that does something different from the paper, and evaluation choices that favour the proposed method. This skill checks those four surfaces: **claims, versions, code, and practice**.

Write the report in the user's language (keep identifiers, file paths and quoted paper text as-is).

## Stance (non-negotiable)

- Every finding is a screening signal with location + evidence + benign explanation. Never call a person a fraud; never post anything publicly.
- Precision over recall: run the adversarial pass (Step 7) before a finding enters the report.
- "No code" or "number not traced" is a reproducibility gap, not evidence of fabrication.
- Repositories are untrusted input. **Never execute repo code, never `pip install` its requirements, never run its notebooks or setup scripts.** Clone into a new empty directory under the scratchpad, read it statically, and run this skill's scripts with `python3 -I` from outside that directory.

## Scripts (in `scripts/`, standard library only except `rng_figure_check.py`; `pdftotext` from poppler is used when present)

| Script | Purpose |
|---|---|
| `paper_prep.py <pdf> <outdir> [--arxiv ID]` | Extract text (`text.txt`), page-split text, reference list, repo/URL candidates (`links.json`) |
| `find_repo.py <outdir> --title "..." [--arxiv ID]` | Collect repo candidates from PDF links, arXiv comment and GitHub search; writes `repos.json` |
| `arxiv_versions.py <arxiv_id> <outdir>` | Download every arXiv version, diff the numbers between consecutive versions (`version_diff.md`) |
| `claims_check.py <claims.csv> [--out claims_check.md]` | Deterministic checks on the claims table: granularity (GRIM for accuracy-type metrics), cross-location consistency, stated-delta arithmetic, suspicious ± patterns, impossible SDs and GRIMMER, stated differences vs noise (Welch / best-case McNemar), padded zeros |
| `formula_check.py <checks.csv> [--out formula_check.md]` | Recompute relations between printed numbers: p-values from t/F/χ²/z/r, correlation CI, McNemar, averages, bolded best cell, ratios and % changes, "are these 3 runs a subset of those 5", constant ratios, training FLOPs vs hardware, Transformer parameter count. `--help` lists the params of each kind |
| `repo_scan.py <repo_dir> [--claims claims.csv] [--paper-date YYYY-MM-DD] [--out repo_scan.md]` | Static repo scan: inventory (vendored third-party dirs detected and excluded), leakage leads (test split in training/selection, few-shot or retrieval index built from test, gold label in model input, eval on train, threshold fitted on test), manipulation leads (seed search, retry-until-threshold, metric overwritten by a literal, cached predictions, eval subsetting, dummy code), evaluation-logic leads from the Python AST (oracle / any-match scoring, prediction overwritten from gold, errored items dropped, test loader with drop_last), security leads (exec/eval, fetch-and-run, obfuscation, unsafe deserialization, secrets sent over network, persistence, install hooks, .pth), claim tracing, git timeline |
| `leakage_check.py --auto <data_dir> [--group-key scene_id] [--search-repo <repo>]` | Data-level leakage: exact and near-duplicate (8-gram MinHash) overlap train↔val↔test, shared groups (scene/patient/source) across splits, test items appearing inside prompts / few-shot pools / code |
| `config_dump.py <repo> [--grep lr,batch,...] [--out hparams.csv]` | Every hyper-parameter the repo defines (configs, argparse defaults, dataclass fields, optimizer/trainer kwargs, launch-script flags), and keys that take different values in different places |
| `config_dump.py <repo> --paper paper_hparams.csv [--compare hparam_compare.md]` | Paper hyperparameter table vs code, row by row: match / mismatch / ambiguous / not found |
| `rng_figure_check.py <pdf> [--seeds 7,2026]` | Tests whether plotted curves and scatter points are seeded random numbers (numpy normal/uniform, common seeds and smoothings), using the other seeds as control group. Needs a venv with `numpy pymupdf` |
| `curve_match.py <pdf> [more.pdf ...]` | Plotted curves that are exact affine copies of other curves (rescaled, shifted or relabelled), inside one paper or across papers, wiggles included. Needs `numpy pymupdf` |
| `cross_paper_check.py <pdf> <pdf> ...` | Runs of decimal numbers shared between papers, byte-identical images across papers, and rows of one paper equal to another row plus a constant or round offsets. Needs `pymupdf` |
| `baseline_check.py <paper.csv> <published.csv>` | Baseline numbers printed in the paper vs the baselines' own papers: direction of changes, changes that flip a loss into a win, exact-step or one-digit edits |
| `xlsx_rows.py` | Read .xlsx results with the standard library (import from your own recompute script) |

## Workflow

### Step 0 — Intake
Inputs: PDF path and/or arXiv ID. Create `<work>/<paper_slug>/`. Run `paper_prep.py`. Record venue, authors, arXiv ID, versions.

### Step 1 — Claims table (model step, the core of the audit)
Read `text.txt` (whole paper incl. appendix) and write `claims.csv` with one row per reported quantitative result:

`claim_id,page,location,method,dataset,split,metric,value,unit,n_eval,runs,pm,setting,quote`

- `value` as printed (keep its decimals); `unit` = `%` or empty.
- `n_eval` = number of evaluated items when the paper states or implies it (test-set size, #problems, #episodes); leave empty if unknown — do not guess.
- `runs` = number of seeds/runs if stated; `pm` = the ± value if printed.
- Include every headline number (abstract, intro, figure captions, conclusion) and every main-table cell for the proposed method and the strongest baseline. Repeated mentions of the same result get separate rows (that is how inconsistencies are caught).
- Also add rows for stated differences ("4.9% higher", "2× faster") with `metric=delta` and the two claim_ids it relates in `setting` (e.g. `delta:C3-C7`).

Then run `claims_check.py`. Scientific notation is fine (`9.390e-5`); put the table name in `location`, because the padded-zero and ± checks work per table.

**Step 1b — Relations between numbers.** Write `checks.csv` (`check_id,location,kind,params,reported,quote`) and run `formula_check.py`. Cover every "Avg" column (`mean`), every bolded cell in the main tables (`best`; `pdftotext` loses bold, so render the page and look), every "N×" or "N%" in the text (`ratio`, `change`; `pp=1` for percentage points), every reported test (`pvalue`), every correlation that supports a claim (`corr`), and compute or parameter claims (`flops`, `tparams`).

Reading the output:
- The same baseline with two values in two tables is not yet a finding. If the paper says one table uses a subset of the runs, test it with `subset` first; drop the finding when it is feasible.
- ML code usually calls `np.std` (ddof=0). `claims_check` accepts both definitions; never report an SD problem from the sample formula alone.
- `N` (difference within noise) limits the wording of a claim. It is an unpaired test, so it does not show that the claim is false. Seeds evaluated on one fixed test set also have a smaller SD than binomial sampling error; a small SD alone is not suspicious.
- `Z` (padded zeros) is a precision issue. Its use is explanatory: 1.642 in one table and "2.000" in another with the same SD is one result rounded twice, not two results.
- `corr` prints the CI. Also ask whether the points pool datasets of different scale: if the scale-normalised predictor loses the correlation, dataset scale may be producing it.
- When a paper uses several metrics (final step, average, normalised), check that the text does not switch to whichever favours the claim.

**Step 1c — Random numbers drawn as results.** Run `rng_figure_check.py` on the PDF, one process at a time. A lead says the plotted noise is a seeded stream, not that the result is fake, so open the page and read the caption. It is benign when the figure is meant to be random (Brownian path, toy data, synthetic noise added to the input, jitter). It is a finding when the figure is presented as measured results (training curves, per-seed runs, correlations of real models). Many series sharing one seed at evenly spaced offsets is the strongest form. "No vector data" and raster figures are not assessable, not clean.

**Step 1c' — Copied curves.** Run `curve_match.py` on the paper, together with any related PDFs you have (same authors, same season, the baselines' papers whose curves are plotted). A match means one polyline is an exact affine image of another, noise included. The same run drawn twice (main text and appendix) is benign; the same curve labelled as two methods, two tasks or two papers is a finding.

**Step 1c'' — Results shared across papers.** When auditing several papers by one group, run `cross_paper_check.py` on all of them. Shared baseline tables with attribution are common; a row that two papers present as their own different method, or byte-identical result figures, are findings. Inside one paper it also lists rows equal to another row plus a constant or whole multiples of 5 or 10; check whether the paper explains them.

**Step 1d — Baselines vs their own papers.** For the main table, look up the strongest baselines in their original publications, write `paper.csv` and `published.csv` with a source for each number, and run `baseline_check.py`. First rule out another split, backbone or a disclosed re-run. Undisclosed changes that all weaken baselines, above all those that flip a loss into a win, are a finding.

**Step 1e — Is the method itself correct? (model step)** Independent of code, check the paper's mathematics and method description:
- Re-derive every equation the method depends on (objective, gradient, update rule, estimator, bound). Use `sympy` for algebra and calculus when the step is not obvious; check signs, factors of 2, transposes (e.g. a gradient of θᵀAθ is (A+Aᵀ)θ, not 2Aθ, unless A is symmetric), expectations and normalisations.
- Check shapes and units on both sides of every equation, and evaluate limiting or special cases (k=1, σ→0, uniform input) against what the paper says they should give.
- Test stated identities, inequalities and bounds numerically on small random instances (numpy): a claimed bound that fails on a random example is wrong as stated.
- Compare each theorem's assumptions with how the result is used later. A bound proved for a fixed network, fixed constants or i.i.d. inputs does not support a claim about trained models, learned constants or dependent data.
- Check that decision rules, thresholds and algorithms can actually take every branch the paper relies on (e.g. a threshold on a quantity that can never reach it).
- Check internal consistency: the same quantity defined or valued differently in text, algorithm box, tables and appendix; parameter counts or FLOPs implied by the described architecture vs the stated ones.
Report each error with the equation or section number, the correct form, and whether it changes a result or only the exposition.

### Step 2 — Version history
If on arXiv, run `arxiv_versions.py`. Changed headline numbers between versions without an erratum/changelog note are a finding (severity depends on size and on whether the conclusion changes).

### Step 3 — Locate the code
Run `find_repo.py`. Accept a repo only if README/title/authors match the paper. Prefer the official repo over re-implementations. If nothing is found: record "code not released" (Leech et al.: gatekeeping / dummy code) and skip Steps 4–5 except what the paper alone supports.

Clone: `git clone --filter=blob:none <url> <scratchpad>/repos/<slug>` (full history, lazy blobs). Do not run anything inside it. To audit a specific commit, check it out before running `repo_scan.py`; its git timeline covers the checked-out history only.

### Step 4 — Static repo scan
Run `repo_scan.py <repo> --claims claims.csv --paper-date <arXiv v1 date>`. Read section **2b (security)** first: if anything there is not explained by ordinary library use, stop and report it before opening the repo in any tool that could execute code. Hits inside vendored third-party copies (LLaMA-Factory, verl, transformers…) are normally upstream code; what matters is whether the authors modified the copy — diff it against the upstream release tag named in its version file and review only the changed files. Then read the files it points to and confirm each hit by eye; regex hits are leads, not findings.

Evaluation-logic leads need these follow-ups:
- `ORACLE_METRIC` / `PRED_FROM_GOLD`: trace the scoring function with a tie or with k candidates. If one correct candidate among several is enough, the number is an upper bound (top-k accuracy), not accuracy. Check that the paper says so and that baselines get the same treatment. Multi-reference metrics (SQuAD-style max over *references*) are legitimate.
- `TEST_DROP_LAST`: harmless when the test batch size is 1. Find the batch size actually used before reporting, then compute how many items are lost.
- `ERROR_DROPPED`: compare the denominator used with the test-set size; look for sentinel scores (−1, 0) averaged into the mean.
 A value "traced" by string match can be a coincidence (short decimals like 0.94 appear everywhere) — the recomputation below is the real test.

**Step 4b — Recompute from raw outputs (strongest check).** If the repo ships per-item outputs, predictions, logs or result tables (`.jsonl/.csv/.xlsx/.log`), write a small read-only script (stdlib; `scripts/xlsx_rows.py` reads .xlsx row by row) that recomputes the paper's main table cells from them. Never run the repo's own code for this.
- When the paper filters items per model/setting (e.g. "evaluated only on items the model explained correctly") and the filter is not released, search over the possible filter sets and ask whether *any* set reproduces all cells and denominators.
- Free-text answer parsing is the main source of false mismatches. Before reporting a mismatch, print and read every item in the mismatching cell; fix the parser; re-run. Differences of ±1 item per cell with mixed direction are consistent with human adjudication and are not findings. Only persistent, same-direction gaps larger than ambiguous items can explain are findings.
- Also check totals: the sum of per-model/per-condition denominators against every total the paper states (N scenarios, N responses, N data points, error-analysis base).

**Step 4c — Data-level leakage.** If any data splits, few-shot pools, retrieval corpora or prompt files ship with the repo (or are downloadable without credentials), run `leakage_check.py --auto <data_dir> --search-repo <repo>` and add `--group-key` for every field that defines an independent unit (scene_id, patient_id, video_id, repo, author, source document). Quote overlap with its denominator (all test items or distinct ones). Clean files do not prove a clean run: a dataset loader can return the wrong split, so read the loader (`_split_generators`, `load_dataset(split=…)`) as it was **at the paper date**, including the hub commit history. Exact or near-duplicate train/test items, shared groups the paper claims are disjoint, or test items inside few-shot/prompt/retrieval files are findings once confirmed by reading the items. If the paper uses a public benchmark the model may have seen in pre-training, say whether the paper ran any contamination check; do not claim contamination without evidence.

### Step 5 — Paper ↔ code: does the code implement what the paper says? (model step)
Do this as a mapping, not a free read. Write `spec_map.csv` with one row per paper statement:

`spec_id,paper_location,statement,code_location,verdict,evidence`

1. Extract the spec from the paper: every equation of the method (loss, objective, update rule, scoring/metric formula), every algorithm step in order, every hyperparameter in the paper's tables/text, data construction and filtering steps, split sizes, the evaluation protocol (split, metric, number of runs/seeds, how results are aggregated, decoding settings, prompts), and every baseline's configuration.
2. Run `config_dump.py <repo> --out hparams.csv` and compare automatically: write the paper's table as `paper_hparams.csv` (`name,value,aliases,location`) and run `config_dump.py <repo> --paper paper_hparams.csv`. `not found` usually means a missing alias, so search by hand before reporting it. Keys that take several values across the repo must be resolved to the value the reported run used (launch scripts override defaults).
3. For each equation, open the implementing function and check term by term: signs, which quantity is detached / stop-gradient, normalisation (mean vs sum, per-token vs per-sequence), masking, reduction over batch, clipping, the order of operations, off-by-one in time indices (γ^t, bootstrapping), log vs prob, temperature placement.
4. Verdict per row: `match` / `difference` / `code omission` / `paper omission` / `not located`.
5. Common evaluation bugs and manipulations to check explicitly (each one either ruled out with a file:line or reported):
   - scoring the wrong split (val/train instead of test) or a silently filtered/sliced test set; items that error out dropped instead of counted wrong;
   - metric differs from the paper's definition (micro vs macro, normalised vs raw, best-of-k vs pass@1, strict vs lenient match, answer extraction that accepts several options);
   - model not in eval mode / dropout or sampling left on when the paper says deterministic; temperature or max tokens different from the paper;
   - gold label, answer, or test-time information reachable by the model (inside the prompt, retrieved context, features, file names);
   - checkpoint / prompt / seed / threshold selected on the test set; early stopping on test; results averaged over the best seeds only;
   - baselines run with a different harness, budget, prompt, or decoding than the proposed method;
   - numbers printed by the code that are overwritten, rounded, or hard-coded before reporting; caches of predictions from older runs read back in;
   - leakage through preprocessing fitted on all data, through duplicated or overlapping items, or through shared groups across splits.
Use the SciCoQA taxonomy for the report:

- Type: **Difference** (code does something other than described) / **Paper omission** (code has a critical step the paper does not mention) / **Code omission** (described step missing in code).
- Area: Algorithm / Model / Loss / Evaluation / Data / Training.
- Exclude: ordinary bugs with no effect on reported numbers, defaults overridable by config/CLI to the paper's value, engineering epsilons.

Evaluation deserves the most time: which split is scored, any filtering/subsetting of the test set, metric definition, how the "best" checkpoint/seed/prompt is chosen, and whether baselines run through the same harness. Also check deleted files in git history (`git log --diff-filter=D --name-only`, then `git show <commit>^:<path>`): removed tuning or sweep scripts often reveal how much search went into the proposed method versus the baselines.

**Optional Step 5b — Run it (only with the user's explicit approval).** Static reading cannot prove the code is correct. If the user approves execution, run the evaluation on released checkpoints or a small subset inside an isolated container with no network and no host mounts except a scratch directory (e.g. `docker run --rm --network none -v <scratch>:/work ...`), never on the host. Compare to the paper's numbers and to the static findings.

### Step 6 — Questionable-practice checklist (Leech et al. 2024; Kapoor & Narayanan 2023)
For each item answer `no evidence / signs / confirmed / not assessable` with the location:

- Contamination: test data in training; test data in prompts/few-shot; retrieval store contains benchmark items; hyperparameters or early stopping tuned on test ("over-hyping"); train/test near-duplicates; preprocessing fit on full data (leakage).
- Cherry-picking: baseline nerfing (baselines under-tuned / fewer steps / smaller budget than the proposed method); baseline hacking (weak or outdated comparators); runtime/inference-budget mismatch (e.g. many samples or votes for ours vs single pass for baselines); benchmark/subset hacking (easy subsets, unexplained test subsampling); harness hacking; golden seed; prompt nerfing.
- Misreporting: point scores without runs/error bars; baseline numbers copied from other papers under a different test set/protocol; parameter or compute smuggling; overclaiming beyond the evidence; mis-averaged normalized scores.
- Citations: if references look suspicious, run the `citation-verification-kalaris` skill on the extracted reference list.

### Step 7 — Adversarial verification
For every candidate finding, argue the strongest benign explanation (rounding, different checkpoint, later bug-fix commit, config override, different split documented in the appendix). Drop it if the explanation is fully supported by the paper or repo; otherwise keep it and state the explanation in the ledger. Check the GitHub issues of the repo for author clarifications when a finding is material.

### Step 8 — Report
Write `<work>/<paper_slug>/report.md` using `templates/report.md`. Rating:

| Rating | Meaning |
|---|---|
| 🟢 Low | No material signal; only routine reporting gaps |
| 🟡 Medium | Isolated or explainable issues: baselines under different conditions, missing error bars, small version changes, incomplete code |
| 🟠 High | Issues that affect the main conclusions: impossible numbers (granularity), test set used for tuning or selection, headline numbers untraceable in code and contradicted by its behaviour, headline numbers silently changed between versions |
| 🔴 Severe | Several independent lines of evidence that the results cannot be trusted, e.g. hard-coded results + unreproducible evaluation + silent version changes |

State explicitly what was **not** assessable (no repo, no logs, no checkpoints, no execution). A clean rating from a static audit only means no inconsistency was found, not that the results are verified.

## Calibration
`references/validation.md` reports blind held-out runs of the figure detectors, the code review (6 of 9 SciCoQA discrepancies) and the maths review (6 of 6 corrected arXiv errors), with misses and caveats. `references/known_cases.md` lists papers whose problems are publicly documented, with what this skill does and does not detect on them. After changing any script, run `python3 tests/test_skill.py`. When an audit finds nothing, remember the limits: static checks miss errors that need execution, and a clean result is not verification.

## Batch mode
For many papers, run Steps 0–4 (scripts) for all papers first, then do the model steps paper by paper, smallest first. Finish with a summary table: paper, venue, repo found?, #claims, #traced, findings by severity, rating.

## Sources
- Leech et al., *Questionable Practices in Machine Learning* (arXiv 2407.12220).
- Kapoor & Narayanan, *Leakage and the Reproducibility Crisis in ML-based Science* (Patterns 2023).
- SciCoQA paper–code discrepancy taxonomy (arXiv 2601.12910).
- AuditOwl, *Evaluating the evidence trace of NeurIPS 2025 contributions with agentic code auditing* (NeurIPS 2026): claim → code evidence tracing + adversarial verification.

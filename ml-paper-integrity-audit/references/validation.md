# Held-out validation of the figure and cross-paper detectors

Run on 2027-01-01. The point is isolation: the detectors were written from cases already read, frozen, and then run
blind on proven cases that no design step had seen. Only then were the labels opened.

## Design (development) material
- `rng_figure_check.py`: Agent-Reflex (ICLR 2027) and the mechanisms described in the ETH SRI Lab post
  "Numerical Irregularities in ICLR 2027 Submissions" (2026-12-18): seeded numpy streams, smoothing, scatter.
- `curve_match.py`, `cross_paper_check.py`: the ETH write-ups of GEAR, ReL-WM, FedPAC/FedLore, DP-Merging and MuLoRA.
- All 65 written-up ETH cases count as development material: an earlier session had read the opening lines of each.

## Held-out set
ETH's search data (`iclr2027-submissions.json`) also lists 113 flagged ICLR submissions from 2022 to 2026. Neither
design session had seen them. Their one-line labels (category and page or figure) were stored unopened. 41 of the 113
are on arXiv; for each, v1 and the last version before 2026-12-18 were downloaded (65 PDFs).

Frozen code: skill commit `936edfb`. The blind run used it unchanged. Scoring rules were fixed after the run in one
respect only: pairs between two versions of the same paper were excluded, since they share everything.

## Results (held-out, blind)

| Category | Assessable papers | Detected | Notes |
|---|---|---|---|
| Synthetic curves from random numbers | 32 | 16 on the labelled page, 19 within 3 pages (59%) | 2 more had leads on other pages only; 2 raster-only papers not assessable |
| Copied and rescaled curves | 4 (partner paper also in the set) | 4 (both pairs) | 3 more not assessable: the source paper was not in the set |

Cross-paper curve matches found 3 paper pairs: the 2 labelled copy pairs, and 2 curves shared by two papers that are
both labelled as random-number figures (consistent with the same seeded stream reused). No unlabelled pair.

### Misses (11 random-number papers)
- About half: no polyline or marker group is extracted on the labelled page although the page is vector, i.e. the plot
  uses primitives the extractor does not read (bars, Bézier markers, split segments).
- The rest: curves or markers were extracted but no tested generator, seed or smoothing explained them
  (e.g. other generators such as `torch` or Python's `random`, other seeds, other transforms).
These were not tuned on: any change would need a new held-out set.

## Negative control: 46 papers of one lab (2025–2027)
Nothing here is known to be fabricated, so every lead must be read.
- `rng_figure_check`: 2 leads, both benign on reading (a Brownian-motion illustration and a disclosed noisy input).
- `curve_match`: 0 cross-paper matches; 77 within-paper matches in 6 papers, all the same curve on two different pages.
- `cross_paper_check`: shared number runs and images only between two copies of the same paper (arXiv and venue PDF),
  two 8 KB logos, and one short run shared by two papers. Offset rows: the first version reported 1,770, almost all
  rows of one repeated value; after requiring three distinct values per row (fixed on this control set, not on the
  held-out set) it reports 2, both coincidental.

## What this does and does not show
- Detection of random-number figures is useful but partial (about 6 in 10 when the figure is vector); a clean result
  is not evidence of genuine data.
- The copied-curve check worked on every case where both papers were available; its main limit is that the source
  must be in the corpus.
- Duplicated result rows, lowered baselines, inconsistent statistics and text reuse had no assessable held-out cases
  here; those checks remain validated only on synthetic tests and development cases.

---

# Held-out validation of the code and method reviews (model steps)

Run on 2027-01-01, same isolation rule. Each case was audited by a separate agent that saw only the paper and the code
at the stated commit (or only the arXiv v1 of the paper). It was told not to open issues, pull requests, later
commits, later versions, abstract pages or web searches. Labels were opened only after all audits finished.

## Code that does something other than the paper (SciCoQA)
Source: SciCoQA real split v1.1 (UKP Lab, ACL 2026; 92 paper–code discrepancies collected from GitHub issues and
reproducibility reports). Eligible: type "Difference", repositories whose file names had not been displayed during
setup. 10 repositories drawn with a fixed seed; one (C3) was skipped because its paper is only on OpenReview.

| Case | Labelled discrepancy | Found |
|---|---|---|
| C1 KSD-Bayes | Jacobian of the robust weight uses the wrong denominator in rows 3–5 | yes |
| C2 Sparse-RS | patch-size halving schedule differs from the paper | yes |
| C4 SKS | second feed-forward block is 150 wide, paper says 200 | yes |
| C5 NCSN | dilation rates and filter counts of the RefineNet cascades | no (they are in Appendix A, absent from the PDF the agent had) |
| C6 Graphormer-PyG | edge encoding recomputed in every attention head | no |
| C7 NeRF-SLAM | depth covariance uses L⁻¹ where L⁻ᵀ is needed | yes |
| C8 CMT | projection applied before pooling, paper puts it after | yes |
| C9 LLM threat model | MoE FLOPs counted with total instead of active parameters | no |
| C10 arXiv recommendation | similarity column overwritten inside the loop | yes |

Labelled discrepancies found: 6 of 9 (6 of 8 excluding C5). For reference, the SciCoQA paper reports that its best
model (GPT-5) detects 45.7% of real discrepancies under its own protocol; the settings differ, so this is context only.
Each audit also reported about 7 further findings that SciCoQA does not label; they were not verified here, so the
precision of the code review is unknown.

## Errors in the paper's own mathematics (arXiv corrections)
Source: arXiv papers in cs.LG, stat.ML, cs.CV, cs.CL and cs.AI whose later-version comment states that an error in a
named proof, theorem, lemma, equation or method was corrected. 1,312 candidates screened by an agent that did not
audit; 6 kept (topics: privacy, imaging, NLP, constrained RL, NMF, energy-based models). Auditors received only v1.

| Case | Error the authors later corrected | Found |
|---|---|---|
| F1 2011.14572 | proof of Proposition 1 | yes (sensitivity bound, with counter-example) |
| F2 2309.16899 | proof of Lemma 1 and statement of Theorem 2 | yes (both) |
| F3 2104.08646 | Proposition 1 | yes (sign error, Bayes weighting) |
| F4 2206.05850 | proof of Lemma 4 | yes |
| F5 2010.16223 | Section 2.3 and Table 1, updates wrong for β ∈ (1,2) | yes (with counter-example) |
| F6 2307.06431 | proof of Theorem 1 (Appendix A1) | yes |

Corrected errors found: 6 of 6. Each audit also reported 4–5 further errors with numeric or symbolic checks; the
authors did not acknowledge those, and they were not verified here.

## Caveats
- Small samples (9 and 6). The rates are evidence that the steps work, not precise estimates.
- Possible memorisation: GitHub issues, reproducibility reports and corrected arXiv versions may be in the model's
  training data. The audits had no access to them during the run, but recall from training cannot be excluded.
- Unverified extra findings: precision is unknown for both reviews.
- Isolation detail: `repo_scan.py` prints the git history of whatever is checked out. In blind runs, check out the
  target commit before scanning; two agents ran it on the default branch first and reported seeing the commit list.

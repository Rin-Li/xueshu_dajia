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

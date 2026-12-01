# CA-MF-RecNAS reference implementation

This is a revised method, not an empirical release. The original manuscript's numerical results do not validate the changed model. No actual benchmark scores are packaged. Synthetic data appear only inside the unit/smoke test; do not publish those values.

## Environment and datasets

Python 3.11+; install requirements and a PyTorch build appropriate for your GPU. `python -m pip install -r requirements.txt`.

- MovieLens 100K: https://grouplens.org/datasets/movielens/100k/ (extract `u.data`).
- MovieLens 1M: https://grouplens.org/datasets/movielens/1m/ (extract `ratings.dat`).
- Amazon Review Data 2018, Movies and TV: https://nijianmo.github.io/amazon/ (ratings-only CSV with columns item,user,rating,timestamp, or category JSON-lines gzip with reviewerID, asin, overall, unixReviewTime). A tractable named subset is acceptable if the selection is fixed before experiments, disclosed and checksummed. Full category experiments can be extremely expensive. Dataset licenses apply; do not redistribute restricted data.

The loader accepts a generic headered CSV with `u,i,r,t` using `--kind csv`. Check input column order against dataset documentation. Global chronological cutoffs and cold user cohorts are fixed by split seed 17; the run seed controls stochastic training and search. User IDs in per-user outputs are raw pseudonymous dataset identifiers; review data-sharing conditions before publishing raw logs.

## Verify and run

```sh
python test_recnas.py
python recnas.py --kind ml100k --data /path/to/u.data --out runs/ml100k/adaptive/17.json --device cuda --seed 17
python run_benchmarks.py --ml100k /path/to/u.data --ml1m /path/to/ratings.dat --amazon /path/to/Movies_and_TV.csv --out runs --device cuda
python summarize.py runs --out summary
```

Default benchmark runner schedules 3 datasets x 9 core variants x 10 seeds = 270 searches. This is computationally expensive. The candidate-evaluation budget is soft, includes compulsory calibration, and excludes final training/test and controller overhead. Use actual measured time and report overshoot. Budget defaults to 86,400 seconds per search, not a guaranteed runtime. For a CPU development run, use `--device cpu --population 6 --calibration 6 --generations 1 --promote 1 --low-epochs 1 --full-epochs 1 --history 10`; these settings are not the manuscript benchmark configuration.

The JSON logs include data checksum, seed/configuration, split counts, candidate measurements, validation Pareto archive, operator history, warm/cold/masked test metrics and per-user rank-derived metrics. `summarize.py` computes run-level intervals and paired Wilcoxon/BH results; missing observations stay missing. The no-diversity objective is different from the full objective, so its native HV is not directly comparable. Compare constituent metrics or recompute common objectives.

## Remaining research work

Implement and validate BPR-MF/popularity, LightGCN, SASRec and ColdNAS under the identical temporal protocol. Conduct the separate promotion audit and catalog/training-sparsity scaling study; add peak GPU memory and controlled serving latency measurements. Add support-gate and reranking-only ablations and utility weight sensitivity. The reference implementation is single-device and prioritizes traceability over performance. The manuscript explicitly identifies these outstanding requirements. Do not submit tables marked pending as measured evidence.

The architecture figures are reproducible with `python make_figures.py` from the manuscript bundle. Figures are methodological diagrams, not measured result plots.

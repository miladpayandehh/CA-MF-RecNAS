<div align="center">

# CA-MF-RecNAS

### Cost-Aware Multi-Fidelity Neural Architecture Search for Robust and Diverse Recommendation in Multimedia Catalogs

**Resource-aware architecture discovery · Support-conditioned recommendation · Conditional hypervolume promotion**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Research](https://img.shields.io/badge/Release-Research%20Implementation-17428F)
![Status](https://img.shields.io/badge/Benchmark%20Validation-Pending-9E6B25)

**Milad Payandeh · Seyed Mahdi Jameii · Mahdi Bahremand**

[Overview](#overview) · [Method](#method) · [Installation](#installation) · [Datasets](#datasets) · [Experiments](#experiments) · [Reproducibility](#reproducibility) · [Citation](#citation)

</div>

---

## Overview

CA-MF-RecNAS is a research framework for discovering neural recommender architectures under finite computational budgets. Instead of selecting a model solely by ranking accuracy, the framework considers recommendation utility across different user-support conditions, architectural size, and serving latency.

The central idea is to use inexpensive evaluations to inform full-fidelity architecture selection while accounting for prediction uncertainty, evaluation cost, and overlapping prospective improvements in the Pareto archive. A support-conditioned recommender combines user identity and interaction history, while shared-parameter masked training and diversity-aware reranking address incomplete histories and redundant recommendations.

The research focuses on **interaction-based recommendation of known items in multimedia catalogs**. It does not encode images, audio, video, or text, and it does not claim unseen-item recommendation capability.

> **Release status:** This repository contains the reference implementation and a pre-submission manuscript. Core software checks and a small pipeline smoke test have been completed. Full benchmark experiments and the complete comparator suite have not yet been validated. No empirical superiority, published acceptance, or benchmark reproduction is claimed by this release.

## Method

### Architecture and information flow

```mermaid
flowchart TD
    D[Timestamped interactions] --> S[Chronological and identity-disjoint partition]
    S --> T[Warm training events]
    S --> V[Validation queries]
    S --> X[Locked test queries]
    T --> C[Paired low/full fidelity calibration]
    V --> C
    C --> L[Low-fidelity population]
    C --> R[Residual scenario model]
    C --> A[Measured full-fidelity archive]
    L --> G[Typed offspring generation]
    G --> E[Low-fidelity evaluation]
    T --> E
    V --> E
    E --> L
    E --> P[Conditional gain per predicted second]
    R --> P
    A --> P
    P --> F[Full-fidelity training and validation]
    T --> F
    V --> F
    F --> A
    A --> K[Fuzzy rate controller]
    L --> K
    K --> G
    E --> O[Cost-aware operator credit]
    O --> G
    A --> B[Validation-only operating point selection]
    B --> H[Retrain on training partition]
    T --> H
    H --> Z[Final test evaluation]
    X --> Z
    classDef train fill:#e8f4ec,stroke:#146B3A,color:#123d25
    classDef search fill:#eaf1fb,stroke:#17428F,color:#173452
    classDef test fill:#fff3dc,stroke:#a36a13,color:#503608
    class T,H train
    class C,L,R,A,G,E,P,F,K,O,B search
    class X,Z test
```

The diagram describes the intended information boundaries: test outcomes do not update architecture search, calibration, or model selection. The current CLI performs its selected model's test evaluation immediately after retraining; an independent cross-method test-access gate is still required for the complete experimental protocol.

### Core components

| Component | Role |
| --- | --- |
| Support-conditioned representation | Mixes known-user embeddings, a learned prior, and observed history using a support-dependent gate. |
| Typed architecture grammar | Searches embedding width, context encoder, residual block sequence, prediction head, dropout, shrinkage, and reranking weight. |
| Masked-support learning | Uses shared model parameters for original and masked inputs with BPR and consistency regularization. |
| Multi-fidelity calibration | Estimates uncertain full-fidelity outcomes using paired observations and held-out residual scenarios. |
| Conditional promotion | Scores additional scenario-wise hypervolume gain relative to predicted evaluation time, updating temporary references within the promotion batch. |
| Adaptive evolutionary control | Uses archive progress and genotype diversity to determine crossover and mutation rates. |
| Cost-aware operator credit | Adjusts operator allocation using low-fidelity marginal gain and evaluation time. |
| Diversity-aware ranking | Reranks a full-catalog-derived shortlist using training-derived behavioral similarity. |

### Optimization formulation

The primary search minimizes three validation objectives:

$$
F(A)=\left(1-U(A),\;\frac{P(A)}{P(A)+10^6},\;\frac{\ell_{95}(A)}{\ell_{95}(A)+10}\right),
$$

where $U$ is composite validation utility, $P$ is the trainable parameter count, and $\ell_{95}$ is ranking latency in milliseconds. The parameter coordinate is deterministic for a fixed architecture and catalog; utility and latency are obtained through evaluation.

The support gate and conditional promotion rule are defined in the manuscript as

$$
g(n;\tau)=\frac{n}{n+\tau},\qquad \tau>0,
$$

$$
S(A)=\frac{\max\left(0,\widehat q_{0.10}(\{G_j(A\mid\mathcal F_j)\}_j)\right)}{\widehat C(A)+10^{-9}\,\mathrm{s}}.
$$

Here $G_j$ is the additional hypervolume in residual scenario $j$, $\mathcal F_j$ is its working reference, and $\widehat C$ is predicted evaluation cost. Only completed, measured full-fidelity observations enter the persistent full-fidelity archive. The empirical quantile is a risk-sensitive heuristic, not a calibrated coverage guarantee.

## Repository structure

```text
CA-MF-RecNAS/
├── recnas/
│   ├── __init__.py
│   ├── data.py          # Preprocessing, temporal split, support construction
│   ├── model.py         # Typed PyTorch recommender and training loss
│   ├── search.py        # Calibration, promotion, evolutionary search utilities
│   ├── evaluate.py      # Ranking, diversification and latency utilities
│   ├── baseline.py      # Classical baseline model components
│   ├── run.py           # Training, search and evaluation entry point
│   ├── report.py        # Aggregate metrics and paired comparisons
│   └── figures.py       # Data-driven plotting utilities
├── tests/
│   └── test_core.py     # Core software checks
├── manuscript/
│   ├── sn-article.tex
│   ├── sn-bibliography.bib
│   └── figures/
├── requirements.txt
├── VALIDATION.md
├── .gitignore
└── README.md
```

Raw datasets, model checkpoints, run logs, and derived reports are generated or obtained locally; they are not bundled as benchmark evidence.

## Installation

Use Python 3.11 or later. A CUDA-enabled PyTorch environment is recommended for large searches; CPU execution is supported for development and smaller checks. Select a PyTorch build compatible with your operating system, driver, and accelerator using the [official installation guide](https://pytorch.org/get-started/locally/).

From the cloned repository root:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install and check the package:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m recnas.run --help
```

Dependencies include NumPy, pandas, PyTorch, SciPy, Matplotlib, and pytest. For confirmatory experiments, archive the exact resolved environment and accelerator configuration rather than relying solely on minimum dependency versions.

## Datasets

The manuscript defines four public interaction benchmarks:

| Benchmark | Domain | Input format | Source |
| --- | --- | --- | --- |
| MovieLens 100K | Movies | `u.data`, tab-separated | [GroupLens](https://grouplens.org/datasets/movielens/100k/) |
| MovieLens 1M | Movies | `ratings.dat`, `::`-separated | [GroupLens](https://grouplens.org/datasets/movielens/1m/) |
| Amazon Movies and TV 2018 | Movies and television | Ratings-only CSV | [Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html) |
| Amazon Digital Music 2018 | Music | Ratings-only CSV | [Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html) |

Download the original releases from their providers and follow their respective terms. The repository does not redistribute the datasets. Place the files in a local `data/` directory, for example:

```text
data/
├── ml-100k/u.data
├── ml-1m/ratings.dat
├── Movies_and_TV.csv
└── Digital_Music.csv
```

The loader expects headerless files. MovieLens columns are `user, item, rating, timestamp`; Amazon ratings-only columns are `item, user, rating, timestamp`. Confirm the format of the downloaded release before running. Filenames above are local examples, not mandatory upstream filenames.

### Evaluation protocol

- Retain positive interactions with ratings of at least four and deduplicate user-item pairs.
- Compute global temporal boundaries at the 70th and 85th timestamp percentiles after preprocessing.
- Assign approximately 80% of identities to the warm cohort and 10% each to cold-validation and cold-test cohorts using a deterministic salted hash.
- Construct training embeddings and catalog information from warm training events only.
- Use strictly earlier observations as support; evaluate targets within the known training catalog.
- Evaluate unseen users at support caps of 0, 1, 3, and 5, and warm users under 25% and 50% history retention.
- Distinguish observable-prefix candidate exclusion from the controlled full-prefix exclusion diagnostic.

Metadata is optional and used for independent diversity evaluation. Supply a JSON object mapping original item identifiers to nonempty lists of genre or category labels with `--metadata PATH`. The metadata is not an input modality for the recommender.

## Experiments

### Run the primary configuration

The commands below assume the example dataset paths above. Each run must use a new output directory.

```bash
python -m recnas.run --data data/ml-100k/u.data --kind ml100k --out runs/ml100k/A0/17 --device cuda --seed 17
python -m recnas.run --data data/ml-1m/ratings.dat --kind ml1m --out runs/ml1m/A0/17 --device cuda --seed 17
python -m recnas.run --data data/Movies_and_TV.csv --kind amazon --out runs/am-tv/A0/17 --device cuda --seed 17
python -m recnas.run --data data/Digital_Music.csv --kind amazon --out runs/am-music/A0/17 --device cuda --seed 17
```

Replace `--device cuda` with `--device cpu` when appropriate. Full Amazon-scale feasibility has not yet been established; assess memory usage and required cohort coverage first.

### Default configuration

| Setting | Default |
| --- | ---: |
| Variant | `A0` |
| Seed | 17 |
| Population | 40 |
| Maximum generations | 80 |
| Paired calibration architectures | 60 |
| Low / full training epochs | 5 / 50 |
| Low / full training edge fraction setting | 0.20 / 1.00 |
| Search wall-clock budget | 86,400 s |
| Maximum bounded history | 50 |
| Ranking shortlist | 100 |
| Batch size | 256 |

The low-fidelity sampler retains at least one interaction per eligible user, so the realized edge fraction may differ from its nominal setting. Calibration is charged to the search budget. The budget is a soft start limit: only evaluations completed by the checkpoint contribute to its archive. Final retraining and testing are timed separately. The manuscript's initial replication plan uses 12 seeds, 17 through 28; the final sample size requires validation-only power assessment.

### Component studies

The CLI exposes variants `A0` through `A20` and `random_full`. Variant availability does not imply that every paper-level comparison has been fully validated.

For example, to disable masked-support training while keeping the architecture selected by the matching A0 run fixed:

```bash
python -m recnas.run --data data/ml-100k/u.data --kind ml100k --out runs/ml100k/A5/17 --device cuda --seed 17 --variant A5 --fixed-gene runs/ml100k/A0/17/selection.jsonl
```

Use the matched A0 selection for fixed-genotype contrasts A1–A5 and A14. Preserve seeds, data splits, and applicable resource constraints across comparisons. See the manuscript and [validation record](VALIDATION.md) for contrast definitions and implementation limitations. A12 and `random_full` are random full-fidelity controls in the current code, not full-fidelity NSGA-II.

### Outputs and reporting

A successful run produces the following artifacts where applicable:

| Artifact | Contents |
| --- | --- |
| `manifest.jsonl` | Input SHA-256, configuration, preprocessing statistics, software and hardware details |
| `evaluations.jsonl` | Candidate, fidelity, completion time, objectives, cost and status |
| `generations.jsonl` | Archive hypervolume, adaptive rates and operator allocations |
| `calibration.npz` | Predictor parameters and held-out residual arrays |
| `selection.jsonl` | Validation-selected genotype and associated metrics |
| `model.pt` | Retrained model weights and genotype |
| `queries.jsonl` | Per-query outcomes, candidate counts, support and diversity information |
| `summary.jsonl` | Final run status, evaluation metrics, hypervolume and timings |

Generate statistical summaries and plots from actual run records:

```bash
python -m recnas.report runs --out reports
python -m recnas.figures reports --runs runs --out plots
```

The reporting utility produces `status.csv`, `checkpoints.csv`, `run_metrics.csv`, `aggregates.csv`, and `paired_effects.csv` when appropriate. The plotting utility currently covers ranking, controlled support, paired ranking effects, hypervolume trajectories, and Pareto projections. It does not yet generate every panel in the manuscript. Missing measurements are not imputed.

## Reproducibility

The primary evaluation separates ranking quality (HR, NDCG, MRR), behavioral and metadata intra-list diversity, novelty, catalog coverage, parameter count, ranking latency, and search hypervolume. For a defensible comparison, preserve the following with each experiment:

1. Repository commit, exact dataset release and SHA-256 fingerprint, preprocessing and cohort counts.
2. Full configuration, seed, environment versions, hardware and fidelity schedules.
3. All completed and failed candidate evaluations, budget checkpoints and selected architectures.
4. Independent validation-based reference selection and a locked test protocol across methods.
5. Run-level paired effects, sample sizes, confidence intervals, and the prespecified multiplicity correction.

The current reporting module computes exploratory paired t intervals and Holm adjustment within dataset/condition/metric groups. Complete the manuscript's exact inference families and prespecified tests before making confirmatory claims. The 0.9% relative NDCG effect specified in the manuscript is a practical-interest threshold, not a measured improvement.

Query logs may contain original user identifiers. Review dataset terms and privacy obligations before sharing them publicly. Prefer de-identified or aggregated evidence and document any withheld records.

### Verification and implementation coverage

The package's recorded verification comprises five passing unit tests and a small artificial-fixture smoke test of the core pipeline. These checks are software validation, not real-dataset performance evidence. See [VALIDATION.md](VALIDATION.md).

| Area | Current status |
| --- | --- |
| Main recommender and evolutionary search | Reference implementation available |
| Data partitions and full-catalog shortlist | Implemented |
| Classical popularity, BPR-MF, ItemKNN and EASE | Model components available; full comparison orchestration pending |
| External neural baselines and scheduling controls | Incomplete |
| Independent fidelity audit and full sensitivity suite | Incomplete |
| Nested-edge robustness and cross-method test lock | Incomplete |
| Confirmatory benchmark results and all manuscript figures | Pending validation |

Additional alignment work includes the common external objective archive for A6/A15, local-residual handling in A18, activity-stratified latency sampling, peak-memory/MAC measurements, and complete statistical and plotting pipelines. Consult the manuscript for the intended protocol; consult the code for the current executable behavior.

## Manuscript

The associated manuscript is located in [`manuscript/sn-article.tex`](manuscript/sn-article.tex), with references in [`manuscript/sn-bibliography.bib`](manuscript/sn-bibliography.bib). The intended submission venue is *Multimedia Tools and Applications* (Springer Nature). Publication or acceptance has not been established.

To compile, obtain the official Springer Nature LaTeX class and bibliography style from the [journal submission guidelines](https://link.springer.com/journal/11042/submission-guidelines). Place the required template files in the manuscript directory or your TeX installation, then run:

```bash
cd manuscript
pdflatex sn-article.tex
bibtex sn-article
pdflatex sn-article.tex
pdflatex sn-article.tex
```

Full LaTeX compilation was not verified in the recorded test environment. Include only checked methodological diagrams and plots reconstructed from measured outcomes; do not treat illustrative artwork as empirical evidence.

## Citation

If you refer to the current work, use the following provisional manuscript citation. Update it with the verified publication details and DOI if and when these become available.

```bibtex
@unpublished{payandeh2026camfrecnas,
  author = {Payandeh, Milad and Jameii, Seyed Mahdi and Bahremand, Mahdi},
  title  = {Cost-Aware Multi-Fidelity Neural Architecture Search for
            Robust and Diverse Recommendation in Multimedia Catalogs},
  year   = {2026},
  note   = {Research manuscript}
}
```

When citing the benchmarks or external baseline methods, also cite their original publications and dataset providers.

## Contributions and contact

Issues documenting reproducible failures, protocol discrepancies, implementation improvements, or missing experimental controls are welcome. Include the commit identifier, environment, command, expected behavior, and relevant sanitized logs. Do not attach raw private query records.

For research correspondence, contact the corresponding author listed in the manuscript: [Milad Payandeh](mailto:milad71payandeh@gmail.com).

## License and data usage

No software license file is included in the current package. A public repository does not by itself grant permission to reuse, modify, or redistribute its contents. The authors should select and add an explicit software license before distributing the code for reuse. Third-party datasets and dependencies remain subject to their own terms and licenses.

---

<div align="center">

**CA-MF-RecNAS** · Cost-aware search for robust and diverse recommendation

</div>

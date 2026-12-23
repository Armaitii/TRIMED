# TRIMED

The framework combines genomic sequence and experimental chromatin-associated signals, such as MNase-seq and ATAC-seq, with a stochastic simulation of fragment generation and turnover. Simulated fragments can then be measured with the same analysis code used for real cfDNA fragments, enabling direct comparisons between model output and observed data.

> **Repository status.** TRIMED is under active development. The repository organization, script interfaces, and analysis workflows may evolve as the model is refined. This README describes the project's purpose and intended code organization; check the current files and configuration before running an experiment.

---

## Contents

- [Outlook](#outlook)
- [Pipeline at a glance](#pipeline-at-a-glance)
- [Repository layout](#repository-layout)
- [Core modules](#core-modules)
- [Experiment runners](#experiment-runners)
- [Analysis notebooks](#analysis-notebooks)
- [Input data](#input-data)
- [Outputs](#outputs)
- [Typical workflow](#typical-workflow)
- [Status and reproducibility](#status-and-reproducibility)

---

## Outlook

TRIMED is designed to investigate a central question:

**How much of the regional variation in cfDNA fragmentation can be explained by chromatin context and fragmentation dynamics?**

cfDNA fragments are shaped by more than random breakage. Chromatin organization can affect the accessibility of DNA to nucleases, while cutting, fragment immigration, and fragment exit influence which fragments are generated and remain in the observed population. These processes may differ across genomic regions and across biological origins.

TRIMED approaches this question through mechanistic simulation rather than relying only on correlations between input signals and observed fragment patterns. The model uses region-level genomic and chromatin-associated information to simulate fragments, which can then be compared with real fragments using shared metrics.

Three principles guide the project:

1. **Compare simulated and real fragments using the same measurements.** The metrics implemented in `metrics.py` are intended to be applied consistently to simulated and observed fragment data, making differences easier to interpret.
2. **Select genomic regions explicitly.** Region selection is handled separately from simulation so that the regions included in an experiment can be inspected and reused without changing the core model.
3. **Treat mixture and non-mixture experiments as distinct workflows.** Simulations of individual origins and simulations combining different origins answer related but different questions, so they have separate runners and analysis notebooks.

The longer-term aim is to use this framework to understand why genomic regions contribute differently to cfDNA fragmentation patterns and to explore how those differences change when fragments from different origins are combined.

---

## Pipeline at a glance

```text
            Maps/ and other input data
     (genomic sequence, MNase/ATAC signals,
           RNA-seq and supporting files)
                       |
                       v
              Region selection
          (which regions to simulate)
                       |
                       v
                 bed_loader.py
       (loads region-level signal and sequence
           information for the model)
                       |
                       v
                  TRIMED model
       (stochastic fragmentation dynamics,
         including nuclease-related cutting)
                       |
             +---------+---------+
             |                   |
             v                   v
      Non-mixture runs       Mixture runs
      individual origins     multiple origins
             |                   |
             +---------+---------+
                       v
                   metrics.py
       (analyze simulated and real fragments
             using shared metrics)
                       |
                       v
                  results/
                       |
                       v
             Analysis notebooks
        non_mixture/       mixture/
```


---

## Repository layout

The proposed layout separates reusable model code from scripts that launch experiments, notebooks that analyze results, and files used as inputs.

```text
TRIMED/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   └── trimed/
│       ├── __init__.py
│       ├── model.py           # Core TRIMED simulation (from TRIMED.py)
│       ├── bed_loader.py      # Loads sequence and chromatin-associated signals
│       └── metrics.py         # Metrics for real and simulated fragments
│
├── scripts/
│   ├── select_regions.py     # Runs region selection, if used separately
│   ├── run_non_mixture.py    # Runs non-mixture simulations
│   └── run_mixture.py        # Runs simulations across different origins
│
├── notebooks/
│   ├── non_mixture/          # Non-mixture analysis notebooks
│   └── mixture/              # Mixture analysis notebooks
│
├── data/
│   ├── README.md
│   └── maps/                 # Signal maps and supporting input files
│       └── README.md
│
├── results/                  # Generated simulation outputs and figures
└── tests/                    # Tests as the implementation stabilizes
```

---

## Core modules

### `model.py` — core TRIMED simulation

This module contains the main simulation logic currently associated with `TRIMED.py`. TRIMED models cfDNA fragmentation as a stochastic process involving fragment generation and turnover, with chromatin context and nuclease-related cutting contributing to the simulated fragment patterns. The implementation also supports comparisons with simpler baseline assumptions about the fragmentation process.

The model is the central component of the workflow. It should remain separate from experiment-specific paths, plotting, and downstream notebook analysis so that the same implementation can be reused across different runs.

### `bed_loader.py` — region-level input loading

`bed_loader.py` prepares the genomic information used by the simulation. It uses genomic sequence together with chromatin-associated signals, including MNase-seq or ATAC-seq data, to load region-level information for the selected loci.

The purpose of this layer is to connect the experimental tracks and genomic coordinates to the inputs expected by the model. Input formats and the precise representation of accessibility should be documented alongside the corresponding data and code.

### `metrics.py` — fragment analysis

`metrics.py` calculates the metrics used to characterize real and simulated cfDNA fragments. Applying the same metric implementations to both datasets makes it possible to compare their regional trends and distributions without deliberately changing the measurement procedure between them.

The metrics are used in downstream comparisons to investigate which aspects of observed fragmentation patterns are captured by the model and which remain unexplained.

---

## Experiment runners

The scripts in `scripts/` are intended to connect the reusable modules for a particular experiment, manage run-specific settings, and write generated outputs to the designated results location.

| Script | Purpose |
| --- | --- |
| `select_regions.py` | Runs region selection according to RNA-seq or other files in Maps depending on the objective |
| `run_non_mixture.py` | Runs simulations for a single origin (usually blood cells) |
| `run_mixture.py` | Runs simulations involving fragments from different origins and varying mixture compositions. |

Mixture and non-mixture experiments are kept separate because they investigate different experimental settings and are analyzed in separate notebook groups. These scripts are entry points for the workflows; the core simulation and metric calculations should remain in the reusable modules where possible.

---

## Analysis notebooks

```text
notebooks/
├── non_mixture/
│   └── [existing non-mixture analysis notebooks]
└── mixture/
    └── [existing mixture analysis notebooks]
```

The non-mixture notebooks analyze simulations for single origin simulations and compare their metrics with real fragment data. The mixture notebooks investigate how simulated fragment patterns change when origins are combined, including comparisons across mixture compositions.

Notebooks are intended primarily for result inspection, visualization, and interpretation. Keeping the main simulation logic in modules and runners reduces duplicated code and makes it easier to reproduce an analysis after changing a model parameter.

---

## Input data

The `Maps/` directory in the current project contains genomic signal maps and supporting inputs used by the simulation and analysis workflows.

Depending on the workflow, inputs may include:

- Genomic sequence and region-coordinate information.
- MNase-seq bw signals.
- ATAC-seq bw signals.
- RNA-seq data, ChIP-seq and other supporting genomic tracks used in the interpretation.

The exact files required depend on the experiment. Document the source, genome build, assay, processing steps, and expected filename for each input. In particular, keep genome builds consistent between region coordinates, sequence, and signal tracks.

---

## Outputs

`results/` is the intended location for generated simulation outputs, intermediate files needed for analysis, metric summaries, and exported figures. Small representative figures or summary tables may be included when they help explain the project, provided their origin and generation workflow are clear.

---

## Typical workflow

The intended analysis sequence is:

1. **Prepare inputs.** Make the required sequence, signal maps, and supporting data available and verify that their coordinates and genome build are consistent.
2. **Select regions.** Apply the region-selection workflow and inspect the resulting region set.
3. **Run simulations.** Use the non-mixture runner for single origin or the mixture runner for combinations of origins.
4. **Measure fragments.** Apply the metrics in `metrics.py` to simulated and corresponding real fragment data.
5. **Analyze and compare.** Use the matching notebooks to visualize regional trends, compare metrics, and evaluate model behavior.

---


## Status and reproducibility

TRIMED is an active research project. The framework is being developed to investigate the relationship between chromatin context, nuclease-associated fragmentation, and regional cfDNA fragment patterns. Its code organization and model implementation may change as experiments and validation proceed.

For now, treat the README as an overview of the research rationale and intended software organization rather than as a guarantee of a one-command installation.

<div align="center">

<h1>Neural Activity Workbench</h1>
<h3>Computational Neuroscience &amp; Electrophysiological Data Analysis</h3>

<p>Explore neural spike trains, compare behavioral phases, investigate head-direction tuning and export reproducible scientific analyses.</p>

<p><a href="https://github.com/MelissaPosluoglu/neural-activity-workbench/actions/workflows/ci.yml"><img src="https://github.com/MelissaPosluoglu/neural-activity-workbench/actions/workflows/ci.yml/badge.svg" alt="Continuous integration"></a></p>

<p><strong>Python · Pynapple · Neurodata Without Borders · Streamlit</strong></p>

</div>

---

## Overview

Neural Activity Workbench is a personal research software engineering project for exploratory computational neuroscience. It started as **NeuroScope**, a modular Python toolkit for spike-train analysis, and has been extended into a workbench for inspecting recordings, comparing neural activity and documenting analysis choices.

The workbench supports the original local NWB example and a deterministic simulated recording, which makes the interface usable without downloading experimental data. Simulated data are explicitly identified throughout the application.

## Research workflow

| Workspace | Scientific purpose |
| --- | --- |
| Dataset explorer | Inspect observation coverage, behavioral intervals and unit metadata. |
| Spike train explorer | Select a valid recording interval, display a spike raster and calculate population activity in configurable time bins. |
| Firing rate comparison | Compare per-unit mean firing rates between selected behavioral phases using actual observed durations. |
| Head-direction analysis | Compute time-weighted angular occupancy, polar tuning curves and descriptive circular measures. |
| Neuronal unit explorer | Examine interspike intervals, mean rate, ISI coefficient of variation and within-window autocorrelation counts. |
| Neural correlation explorer | Compare complete-bin spike-count correlations across selected units and inspect within-interval cross-correlograms for a selected pair. |
| Research export | Download analysis figures, numeric CSV tables and JSON parameter metadata together as a ZIP archive. |

## Application preview

All screenshots use the synthetic demonstration recording.

### Firing rate comparison

Compare neuronal firing rates across behavioral phases.

![Firing rate comparison](docs/images/firing_rate_comparison.png)

### Neural correlation explorer

Explore pairwise spike-count correlations and temporal relationships between neuronal units.

![Neural correlation explorer](docs/images/neural-correlation-explorer.png)

### Spike train explorer

Inspect recording intervals, individual spike trains and population activity.

![Spike train explorer](docs/images/spike-train-explorer.png)


## Analysis methods

- Spike timestamps are restricted to observed, half-open time intervals.
- Population activity uses explicit bin boundaries, including a final partial bin if necessary.
- Firing rates are calculated as spike count divided by observed time.
- ISIs, autocorrelation pairs and cross-correlation pairs are not joined across recording gaps.
- Spike-count correlations use complete equal-duration bins; constant series are undefined. Cross-correlograms report raw directed pair counts, not inferred connectivity.
- Angular rates use duration-weighted occupancy; unobserved bins remain undefined.
- Circular summaries are descriptive; they are not validated cell-classification or statistical significance tests.

See [analysis methods and limitations](docs/analysis-methods.md) for definitions, units and assumptions.

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python | Analysis, application logic and testing |
| Pynapple | Reading the supported NWB example and original neurophysiology workflows |
| NumPy | Spike timing, interval restriction and numerical calculations |
| Pandas | Tabular analysis results and CSV export |
| Matplotlib | Scientific visualizations and PNG figures |
| Streamlit | Interactive research interface |
| Pytest / unittest | Numerical regression and application smoke tests |
| GitHub Actions | Automated cross-platform tests |
| NWB | Neurophysiological recording format |

## Installation

The project targets Python 3.11 (as in the original implementation). Clone the repository and create an isolated environment:

```bash
git clone https://github.com/MelissaPosluoglu/neural-activity-workbench.git
cd neural-activity-workbench
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
python -m pip check
python -m streamlit run app.py
```

Open the local address displayed by Streamlit (normally http://localhost:8501).

The distribution is named `neural-activity-workbench`. The original `neuroscope` Python import namespace is intentionally retained to keep existing examples and analysis scripts compatible.

## Data sources

### Synthetic demonstration (default)

The seeded simulator generates 18 units across 600 seconds with illustrative phase-dependent and angle-dependent activity. This is artificial data for testing and explaining the workflow. It is not a physiological model validated against experimental or clinical measurements. No data downloads are required to use it.

### Original NWB example (optional, local)

The original project was designed around `Mouse32-140822.nwb` from the official Pynapple head-direction tutorial. According to the original project documentation, the example contains 49 neuronal units (including 31 ADn units) and approximately 6.12 hours of recorded activity.

Download the example file from the [tutorial's linked dataset](https://osf.io/download/jb2gd/) and place it at:

```text
data/raw/Mouse32-140822.nwb
```

Restart the application and choose **Local NWB recording** in the data-source menu. The workbench expects units, behavioral epochs, and the `ry` head-direction signal. Arbitrary NWB schemas are not supported. Raw data are not included in the repository and are ignored by Git.

## Testing

```bash
python -m pytest -v
```

The test suite includes the original Pynapple analysis and NWB validation tests, new deterministic numerical checks, rendering checks for scientific figures, and a headless Streamlit smoke test that visits the six workspaces with the synthetic recording. The CI configuration targets Python 3.11 on Ubuntu and Windows.

After obtaining the original NWB example, run the optional read-only recording validation:

```bash
python scripts/validate_recording.py
```

This validates the adapter, coverage, spike counts, firing rates, directional occupancy, unit-level analysis and neuronal correlations on the actual local file. It does not upload data and is not required for CI.

## Project structure

```text
.
├── app.py                        # Interactive research workbench
├── .streamlit/config.toml        # Application theme
├── src/neuroscope/
│   ├── analysis.py               # Original Pynapple analyses
│   ├── data_loader.py            # Original NWB validation and loading
│   ├── visualization.py          # Original plotting API
│   ├── workbench.py              # Recording model and new numerical analyses
│   ├── workbench_plots.py        # Workbench scientific figures
│   ├── workbench_correlations.py # Observation-aware neuronal associations
│   └── workbench_correlation_plots.py # Correlation and lag figures
├── tests/                        # Original and new regression tests
├── examples/                     # Original standalone scripts
├── docs/analysis-methods.md
└── pyproject.toml
```

## Limitations and responsible use

- The application is intended for exploratory and educational research software development, not medical diagnosis or clinical decision-making.
- Synthetic data must not be interpreted as experimental evidence.
- The NWB adapter targets the structure of the original example dataset; broader compatibility needs dedicated validation.
- Phase comparisons, ISI distributions, autocorrelation counts, spike-count correlations, cross-correlograms and circular summaries are descriptive. No significance, diagnostic or validated neuronal-cell classification is claimed.
- The app reads only the known local example path. It does not upload data to a backend or automatically fetch recordings.
- The original `neuroscope.analysis` and `neuroscope.visualization` modules are preserved for existing example scripts.

## References and acknowledgements

- Pynapple: <https://pynapple.org/>
- Pynapple head-direction tutorial: <https://pynapple.org/examples/tutorial_HD_dataset.html>
- Viejo et al. (2023), *Pynapple, a toolbox for data analysis in neuroscience*. eLife. <https://doi.org/10.7554/eLife.85786>
- Peyrache et al. (2015), *Internally organized mechanisms of the head direction sense*. Nature Neuroscience. <https://doi.org/10.1038/nn.3968>
- Related dataset: DANDI:000056. <https://dandiarchive.org/dandiset/000056>

This personal learning project was developed with AI-assisted guidance. It is not an official Pynapple or Flatiron Institute project.

## License

The project's original MIT license is retained. External data and dependencies retain their respective licenses.

**Author:** Melissa Gül Posluoglu

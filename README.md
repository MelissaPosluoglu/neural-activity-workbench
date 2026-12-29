<div align="center">

<h1>Neural Activity Workbench</h1>
<h3>Computational Neuroscience &amp; Electrophysiological Data Analysis</h3>

<p>An interactive research workbench for exploring neuronal spike trains, comparing firing activity across behavioral states, and investigating temporal and directional patterns in neural recordings.</p>

<p><strong><a href="https://neural-activity-workbench.streamlit.app/">Open the interactive live demo</a></strong> · <a href="docs/analysis-methods.md">Analysis methods</a> · <a href="CHANGELOG.md">Changelog</a></p>

<p><a href="https://github.com/MelissaPosluoglu/neural-activity-workbench/actions/workflows/ci.yml"><img src="https://github.com/MelissaPosluoglu/neural-activity-workbench/actions/workflows/ci.yml/badge.svg" alt="Continuous integration"></a></p>

<p><strong>Python 3.11 · Pynapple · NumPy · Pandas · Matplotlib · Streamlit · NWB</strong></p>
<p>Personal research software engineering project · 2026</p>

</div>

---

## Overview

Neural Activity Workbench brings exploratory neurophysiological data analysis into a single interactive application. It combines numerical analysis, scientific visualization, and reproducible export workflows with explicit recording boundaries, observation durations, and analysis parameters.

The project started as **NeuroScope**, a modular Python toolkit built around a Pynapple head-direction example. Version 0.2.0 extends that foundation with a redesigned research interface, six integrated analysis workspaces, observation-aware computations, and a deterministic demonstration dataset.

The [public live demo](https://neural-activity-workbench.streamlit.app/) uses simulated neural activity. It requires no installation, account, or experimental data download.

## Analysis workspaces

| Workspace | Capabilities |
| --- | --- |
| **Dataset explorer** | Inspect recording coverage, behavioral epochs, unit metadata, and the number of recorded spikes. |
| **Spike train explorer** | Restrict spike trains to a selected observation window, visualize raster plots, and examine population activity at a configurable temporal resolution. |
| **Firing rate comparison** | Compare per-unit mean firing rates between selected behavioral phases, including spike counts, observed durations, and signed rate differences. |
| **Head-direction analysis** | Calculate time-weighted angular occupancy, polar tuning curves, preferred directions, and descriptive circular summaries. |
| **Neuronal unit explorer** | Inspect interspike interval distributions, unit statistics, and raw autocorrelogram counts within a chosen recording window. |
| **Neural correlation explorer** | Explore pairwise Pearson spike-count correlations across complete time bins and inspect directional lag counts for a selected pair of units. |

### Firing rate comparison

An aligned dumbbell chart and numerical comparison table make differences across behavioral phases directly readable.

![Firing rate comparison of simulated neuronal units across wake and sleep](docs/images/firing_rate_comparison.png)

### Neural correlation explorer

A correlation matrix summarizes synchronous spike-count fluctuations, while a cross-correlogram displays the relative timing of a selected neuronal pair.

![Spike-count correlation matrix and cross-correlogram](docs/images/neural-correlation-explorer.png)

### Spike train explorer

The selected time window is linked to the recording timeline, raster plot, and population activity.

![Recording timeline, spike raster, and population activity](docs/images/spike-train-explorer.png)

*All screenshots show the deterministic synthetic recording, not experimental or clinical measurements.*

## Scientific analysis and reproducibility

The workbench is designed to make the conventions behind the results visible rather than treating visualizations as black boxes.

- **Observation-aware analysis:** spike timestamps are restricted to observed half-open intervals. Recording gaps are not treated as continuous data.
- **Duration-aware rates:** firing rates are calculated from spike counts and actual observed durations; population activity retains the actual width of a final partial bin.
- **Time-weighted directional tuning:** angular firing rates use observed occupancy, with undefined rates in unobserved bins.
- **Interval-aware pair analysis:** interspike intervals and spike-pair calculations do not bridge recording gaps. Pearson correlations use complete equal-duration bins; constant count series remain undefined.
- **Reproducible research export:** analysis bundles contain CSV results, generated PNG figures where applicable, and JSON metadata describing the dataset source, selected parameters, observation conventions, and analysis version.

Detailed definitions, units, assumptions, and limitations are documented in [Analysis methods](docs/analysis-methods.md).

## Technology stack

| Area | Technologies |
| --- | --- |
| Programming and numerical analysis | Python, NumPy, Pandas |
| Neurophysiological data | Pynapple, Neurodata Without Borders (NWB) |
| Scientific visualization | Matplotlib |
| Interactive application | Streamlit, custom CSS, styled analytical tables |
| Automated quality checks | Pytest, unittest, GitHub Actions |
| Research outputs | CSV, PNG, JSON, ZIP |
| Public deployment | Streamlit Community Cloud |

## Getting started

The project is developed and tested with Python 3.11. Clone the repository and create an isolated environment:

```bash
git clone https://github.com/MelissaPosluoglu/neural-activity-workbench.git
cd neural-activity-workbench
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the project and its dependencies, then start the application:

```bash
python -m pip install -e .
python -m pip check
python -m streamlit run app.py
```

Open the local address displayed by Streamlit, normally [http://localhost:8501](http://localhost:8501). The synthetic demonstration is available immediately.

The installed distribution is named `neural-activity-workbench`; the original `neuroscope` Python namespace is retained for compatibility with the earlier analysis modules and example scripts.

## Data sources

### Synthetic demonstration (default)

The deterministic simulator uses seed 2026 to generate 18 neuronal units over 600 seconds. Its illustrative activity varies with behavioral phase and head direction. The simulation makes the workflow accessible without external data and is not a physiological model validated against experimental observations.

### Original NWB recording (optional, local)

The original project uses the public `Mouse32-140822.nwb` example from Pynapple's [Analysing head-direction cells tutorial](https://pynapple.org/examples/tutorial_HD_dataset.html). The local recording validation identified 49 units, including 31 ADn units, and about 6.12 hours of observed recording.

1. Obtain the example recording from the [tutorial's OSF dataset link](https://osf.io/jb2gd/download).
2. Place the file at the following path relative to the project root:

   ```text
   data/raw/Mouse32-140822.nwb
   ```

3. Restart the application and choose **Local NWB recording** in the recording-source menu.

The NWB adapter expects the schema of this example, including units, behavioral epochs, and the `ry` head-direction signal. Arbitrary NWB schemas and browser-based file uploads are not supported. Raw data are excluded from Git and are not included in the public deployment.

## Testing and validation

Install the development dependencies and run the test suite:

```bash
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -v
```

The version 0.2.0 local regression run passed **38 tests and 22 subtests**, including numerical edge cases, interval-aware calculations, missing data, scientific figure rendering, and an application smoke test covering all six workspaces. Continuous integration runs the tests using Python 3.11 on Ubuntu and Windows; see [GitHub Actions](https://github.com/MelissaPosluoglu/neural-activity-workbench/actions/workflows/ci.yml) for the latest results.

If the original NWB example is available locally, run the optional read-only validation:

```bash
python scripts/validate_recording.py
```

The script verifies adapter behavior, recording coverage, spike counts, rate calculations, directional occupancy, unit-level statistics, and neuronal correlations. All 12 local recording checks passed during development. These are software correctness checks, not clinical or experimental validation.

## Repository structure

```text
.
├── app.py                              # Interactive research interface
├── assets/                            # Application styles and bundled fonts
├── .streamlit/config.toml              # Theme configuration
├── src/neuroscope/
│   ├── analysis.py                     # Original Pynapple analysis API
│   ├── data_loader.py                  # Original NWB loading and validation
│   ├── visualization.py                # Original plotting API
│   ├── workbench.py                    # Recording model and numerical methods
│   ├── workbench_plots.py              # Scientific visualizations
│   ├── workbench_comparison.py         # Integrated firing-rate comparison
│   ├── workbench_tables.py             # Scientific table presentation
│   ├── workbench_correlations.py       # Spike-count and pair-timing analysis
│   └── workbench_correlation_plots.py  # Correlation and lag visualizations
├── examples/                           # Original standalone examples
├── scripts/validate_recording.py       # Optional local NWB checks
├── tests/                              # Numerical, rendering and app tests
├── docs/                               # Analysis methods and screenshots
├── CHANGELOG.md                        # Development history
├── requirements.txt                    # Runtime dependencies
└── pyproject.toml                      # Package and development configuration
```

## Limitations and responsible use

- This application is intended for exploratory neuroscience and research software engineering. It is not a medical device or clinical decision-support system.
- The synthetic recording is illustrative and must not be interpreted as experimental evidence.
- The application supports a specific NWB example, not every possible NWB schema.
- Firing-rate differences, circular summaries, correlations, and raw lag counts are descriptive measures. They do not establish significance, causality, synaptic connectivity, or validated neuronal-cell classifications.
- The application does not send local recordings to a backend or automatically download experimental recordings.

## References and acknowledgements

- [Pynapple — Python Neural Analysis Package](https://pynapple.org/)
- [Pynapple: Analysing head-direction cells](https://pynapple.org/examples/tutorial_HD_dataset.html)
- Viejo et al. (2023). *Pynapple, a toolbox for data analysis in neuroscience.* eLife. [doi:10.7554/eLife.85786.3](https://doi.org/10.7554/eLife.85786.3)
- [Neurodata Without Borders](https://www.nwb.org/)

Neural Activity Workbench is an independent personal learning and research software engineering project developed with AI-assisted guidance. It is not an official Pynapple or Flatiron Institute project.

## License

The project's original [MIT license](LICENSE) is retained. The bundled Oswald font is distributed under its [SIL Open Font License](assets/fonts/Oswald-OFL.txt). External datasets and dependencies retain their respective terms.

**Author:** [Melissa Gül Posluoglu](https://github.com/MelissaPosluoglu)

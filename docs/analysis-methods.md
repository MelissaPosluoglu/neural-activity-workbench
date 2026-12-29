# Analysis methods

The workbench uses the same array-based calculations for deterministic synthetic data and for the supported local NWB recording. The original Pynapple modules remain available, including their original conventions.

## Observation windows

All new analyses use seconds and half-open intervals `[start, end)`. NWB epoch tags are normalized from lists, arrays or literal list representations into individual labels; multi-tag intervals retain every label. Overlapping or adjacent intervals with the same label are merged; requested intervals are intersected with observed recording coverage. A raster window cannot extend across an unrecorded gap. Durations refer to observed time, not the clock difference between the first and last spike.

## Population activity and firing rates

Population activity is the sum of spikes across selected units in fixed-duration bins. The final partial bin uses its actual width, so the exported summed rate (Hz) is count divided by the bin's observed duration. It is not a per-neuron normalized rate.

Mean firing rate is spike count divided by the selected phase's observed duration. Phase A minus phase B is the exported rate difference in Hz, not a standardized effect size. If phases overlap, estimates are not independent. No hypothesis test is performed.

## Interspike intervals and autocorrelogram

Interspike intervals (ISI) are successive spike-time differences, in milliseconds, within each contiguous observation interval. Intervals spanning unobserved gaps are omitted. ISI CV is the population standard deviation of observed ISIs divided by their mean (undefined for fewer than two ISIs or a zero mean).

The autocorrelogram counts directed spike pairs within a configurable lag range and assigns lag magnitudes to their nearest centered bin (ties away from zero). Self-pairs are excluded; distinct coincident spikes remain valid pairs. Positive and negative lags are mirrored. The output is raw counts, not time-, rate- or edge-corrected. Short recordings and low spike counts limit interpretation. Computational caps require a shorter window if the selected lag range contains too many pairs.

## Head-direction tuning

The direction sample is held until the next sample (zero-order hold); intervals longer than three median sample periods and intervals with nonfinite angle samples are omitted. Observation is clipped to the selected behavioral phase and tracking coverage. Angles are wrapped to [0, 2π), with equal-width angular bins.

For each angular bin, time-weighted occupancy is the sum of overlapping valid sample durations. A unit's rate is its spike count mapped onto those observed samples divided by occupancy seconds; bins with zero occupancy are NaN. The polar plot links available neighboring rates without interpolating across missing bins.

The preferred direction is the argument of the rate-weighted circular vector over observed bins, and the mean resultant length is its magnitude normalized by the sum of finite rates. They are undefined for insufficient observed bins or no firing; preferred direction is also undefined when the resultant is zero. Incomplete angular coverage can bias both measures. They are not validated tests of direction selectivity or neuron identity.

## Neuronal correlations and pair timing

The spike-count correlation matrix is Pearson's correlation coefficient on synchronous counts from complete, equal-duration bins. All chosen intervals are intersected with observed recording support. Bin boundaries start anew within each contiguous interval, and incomplete final bins are discarded instead of assigning shorter bins the same weight. Across disjoint intervals, complete bins are pooled for the descriptive coefficient; missing time contributes no bins. A unit with constant counts has undefined correlation, including its diagonal. At least two complete bins are required. The UI limits selection to 12 units and 80,000 bins.

The cross-correlogram counts distinct reference–target spike pairs at lags within the configured maximum, separately in each contiguous observation interval. Lag is target timestamp minus reference timestamp: positive means the target follows the reference. Zero-lag coincidences across distinct units are counted; pair order reverses the lag signs. Lag bin centers are integer multiples of the selected bin width, with nearest-center assignment (ties away from zero); edge bins contain only pairs within the requested lag range. The full selected observation intervals are used for lag counts, including observed tails excluded from the count correlation. The export records the included duration, full observation intervals, count-column-to-unit mapping, binned counts, correlation pairs, lag counts, and both figures.

These descriptive measurements depend on bin width, observation duration, firing rates, shared input and behavioral nonstationarity. They do not establish causal influence, synaptic connectivity, clinical validity or statistical significance. Raw lag counts are not normalized by time, rate, edge exposure or a shift predictor. Large observations or pair counts trigger bounded-computation errors and should be shortened. If only the pair analysis exceeds a limit, the valid count correlation remains available; export metadata records that lag counts were not computed.

## Reproducible research export

Each analysis ZIP contains CSV tables, generated figures where applicable and `analysis.json` with the source, dataset label, analysis version, observation convention and selected parameters. The synthetic export records seed 2026. A local NWB export records the dataset filename rather than the file content or a private absolute path; it does not establish a cryptographic identity of the source recording.

The synthetic generator approximates point processes with Poisson counts in short time steps and deterministic seeded random draws. Its units and behavioral/angle-dependent rates are illustrative and must not be interpreted as experimental measurements or a validated physiology simulator.

## Local experimental recording validation

The optional `python scripts/validate_recording.py` command loads the original local NWB example and independently verifies half-open spike counts using Boolean masks, observation durations, agreement between population counts and raster events, directional occupancy bounds, and symmetry of raw autocorrelation pair counts. It reports the file's metadata and numerical check summaries without exporting or transferring the original recording. This is a software correctness check, not a validation of scientific conclusions or neuronal-cell classifications.

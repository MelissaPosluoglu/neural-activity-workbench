"""Read-only validation of the workbench on the original local NWB recording."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neuroscope.workbench import (
    from_nwb, exposure, intersect, raster, population_activity, firing_rates,
    head_direction_tuning, isi_ms, unit_summary, autocorrelogram,
)

from neuroscope.workbench_correlations import (
    binned_spike_counts, spike_count_correlations, cross_correlogram,
)


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("[PASS]", message)


def manual_count(spikes, windows):
    # Independent reference, rather than the engine's searchsorted slices.
    return sum(int(np.count_nonzero((spikes >= a) & (spikes < b))) for a, b in windows)


def validate(path):
    if not path.is_file():
        raise FileNotFoundError(f"Local NWB file not found: {path.name}")
    print("Neural Activity Workbench — original recording validation")
    recording = from_nwb(path)
    units = list(recording.spikes)
    duration = exposure(recording.support)
    print(f"Dataset: {recording.name}")
    print(f"Units: {len(units)} | Observed time: {duration / 3600:.3f} hours")
    print("Behavioral phases:", ", ".join(recording.phases))
    check(len(units) > 0 and duration > 0, "NWB adapter and recording coverage")
    check({"wake", "sleep"}.issubset(recording.phases), "Wake and sleep phases available")
    wake = recording.phase("wake")
    start, end = max(wake.tolist(), key=lambda window: window[1] - window[0])
    length = min(30., end-start)
    selected = raster(recording, units, start, length)
    expected = sum(manual_count(recording.spikes[u], [(start, start+length)]) for u in units)
    check(sum(map(len, selected.values())) == expected, "Raster agrees with independent spike counts")
    activity = population_activity(selected, length, .25)
    check(int(activity.spike_count.sum()) == expected, "Population counts equal all raster spikes")
    rates = firing_rates(recording, units)
    for row in rates.itertuples(index=False):
        for phase, count, rate in [("wake", row.count_a, row.rate_a_hz), ("sleep", row.count_b, row.rate_b_hz)]:
            windows = recording.phase(phase)
            observed = exposure(windows)
            expected_count = manual_count(recording.spikes[row.unit_id], windows)
            if count != expected_count or not np.isclose(rate, expected_count/observed):
                raise AssertionError(f"Phase-rate mismatch for unit {row.unit_id} ({phase})")
    check(len(rates) == len(units), "Per-unit phase rates agree with independent counts")
    hd_units = [u for u in units if recording.locations.get(u, "").lower().startswith("adn")]
    print(f"ADn-labeled units: {len(hd_units)}")
    if not hd_units:
        raise AssertionError("Expected ADn unit metadata not found in the original dataset")
    table, circular = head_direction_tuning(recording, hd_units[:3], 36, "wake")
    occupancy = table.occupancy_s.sum()
    coverage = exposure(intersect(recording.phase("wake"), recording.head_support))
    check(0 < occupancy <= coverage+1e-6 and np.all(table.occupancy_s >= 0),
          "Angular occupancy fits observed wake/tracking coverage")
    rate_columns = [column for column in table if column.endswith("_hz")]
    rate_values = table[rate_columns].to_numpy()
    check(np.isfinite(rate_values).any() and np.all(rate_values[np.isfinite(rate_values)] >= 0),
          "Head-direction rates are nonnegative where observed")
    unit = max(units, key=lambda u: len(selected[u]))
    t = recording.spikes[unit]
    windows = [(start,start+length)]
    stats = unit_summary(t,windows)
    isi = isi_ms(t,windows)
    check(stats["spike_count"] == len(selected[unit]) and
          len(isi) == max(0,len(selected[unit])-1), "ISI counts and unit summary")
    acg = autocorrelogram(t,windows)
    check(np.array_equal(acg.pair_count.to_numpy(),acg.pair_count.to_numpy()[::-1]),
          "Autocorrelogram has symmetric directed-pair counts")
    if len(units)<2:
        raise AssertionError("Correlation validation needs at least two recorded units")
    pair = sorted(units,key=lambda u:len(selected[u]),reverse=True)[:2]
    bins = binned_spike_counts(recording,pair,windows,.25)
    independently_counted = np.array([[manual_count(recording.spikes[u],[(a,b)]) for u in pair]
                                      for a,b in zip(bins.starts,bins.ends)])
    check(np.array_equal(bins.counts,independently_counted),
          "Complete-bin spike counts agree with independent Boolean masks")
    matrix,_ = spike_count_correlations(bins)
    reference = np.full((2,2),np.nan)
    variable = independently_counted.std(axis=0)>0
    if variable.all():
        reference = np.corrcoef(independently_counted,rowvar=False)
    elif variable.any():
        i = int(np.flatnonzero(variable)[0])
        reference[i,i] = 1.
    check(np.allclose(matrix,reference,equal_nan=True),
          "Spike-count correlations agree with independent NumPy reference")
    # Independent pair-count total for the same short, contiguous window.
    lag = cross_correlogram(recording,pair[0],pair[1],windows,100,5)
    rev = cross_correlogram(recording,pair[1],pair[0],windows,100,5)
    first,second = selected[pair[0]],selected[pair[1]]
    pair_count = sum(int(np.count_nonzero(np.abs(second-t)<=.1+1e-12)) for t in first)
    check(int(lag.pair_count.sum())==pair_count and
          np.array_equal(lag.pair_count.to_numpy(),rev.pair_count.to_numpy()[::-1]),
          "Cross-correlogram count agrees with independent pairs and reversed lag symmetry")
    print(f"Raster window: {start:.3f} s + {length:.3f} s | {expected:,} spikes")
    print(f"Tracked wake occupancy: {occupancy:.3f} s")
    print("All 12 recording validation checks passed. No source data changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data"/"raw"/"Mouse32-140822.nwb")
    validate(parser.parse_args().data)

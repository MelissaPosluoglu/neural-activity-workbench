"""Observation-aware descriptive relationships between distinct neuronal units.

No hypothesis test, connectivity inference, or adjustment for shared behavioral
state is performed. All spike times use seconds and half-open intervals.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .workbench import intersect, exposure, segments

MAX_UNITS = 12
MAX_BINS = 80_000
MAX_SPIKES = 100_000
MAX_PAIRS = 2_000_000


@dataclass
class BinnedCounts:
    """Full equal-duration bins and integer counts in unit selection order."""
    unit_ids: tuple
    starts: np.ndarray
    ends: np.ndarray
    counts: np.ndarray
    observed_seconds: float
    bin_s: float

    @property
    def included_seconds(self):
        return float(np.sum(self.ends - self.starts))

    def to_frame(self):
        # Positional column names stay unambiguous even if IDs stringify alike.
        frame = pd.DataFrame({"start_s": self.starts, "end_s": self.ends})
        for i in range(len(self.unit_ids)):
            frame[f"unit_{i + 1}_count"] = self.counts[:, i]
        return frame

    def unit_map(self):
        return pd.DataFrame({"count_column": [f"unit_{i + 1}_count" for i in range(len(self.unit_ids))],
                             "unit_id": list(self.unit_ids)})


def binned_spike_counts(recording, unit_ids, windows, bin_s=0.25):
    """Count spikes into equal, complete bins independently in each observed interval.

    Partial tails are discarded (unlike the descriptive population-rate view).
    Neither missing time nor incomplete bins are treated as zeros. Overlapping
    or adjacent windows are merged by the recording interval utilities.
    """
    ids = tuple(unit_ids)
    if not 2 <= len(ids) <= MAX_UNITS or len(set(ids)) != len(ids):
        raise ValueError(f"Select between 2 and {MAX_UNITS} distinct neuronal units.")
    if any(u not in recording.spikes for u in ids):
        raise ValueError("A selected neuronal unit is not in this recording.")
    if not np.isfinite(bin_s) or bin_s <= 0:
        raise ValueError("Spike-count bin width must be finite and positive.")
    selected = intersect(windows, recording.support)
    observed = exposure(selected)
    if observed <= 0:
        raise ValueError("No observed time in the selected intervals.")
    spans = selected[:, 1] - selected[:, 0]
    ratios = spans / bin_s
    if not np.isfinite(ratios).all() or np.any(ratios > MAX_BINS + 1):
        raise ValueError("Too many spike-count bins; select a shorter window or larger bin width.")
    # Allow sub-nanobin floating point roundoff at exact multiples.
    counts_per_interval = np.floor(ratios + 1e-9).astype(np.int64)
    total = int(counts_per_interval.sum())
    if total < 2:
        raise ValueError("At least two complete spike-count bins are required. Increase observation time or reduce bin width.")
    if total > MAX_BINS:
        raise ValueError(f"Too many spike-count bins (maximum {MAX_BINS:,}); select a shorter window or larger bin width.")
    starts, ends, matrices = [], [], []
    for (lo, hi), n in zip(selected, counts_per_interval):
        if not n:
            continue
        edges = lo + np.arange(int(n) + 1) * bin_s
        edges[-1] = min(edges[-1], hi)
        if np.any(np.diff(edges) <= 0):
            raise ValueError("Bin width is too small for the timestamp precision.")
        starts.append(edges[:-1])
        ends.append(edges[1:])
        matrices.append(np.column_stack([
            np.diff(np.searchsorted(recording.spikes[u], edges, side="left"))
            for u in ids
        ]))
    return BinnedCounts(ids, np.concatenate(starts), np.concatenate(ends),
                        np.concatenate(matrices, axis=0), observed, float(bin_s))


def spike_count_correlations(binned):
    """Pearson's r for synchronous count bins. Constant series are undefined."""
    x = binned.counts.astype(float)
    n_units = len(binned.unit_ids)
    matrix = np.full((n_units, n_units), np.nan)
    if len(x) >= 2:
        centered = x - x.mean(axis=0)
        norm = np.linalg.norm(centered, axis=0)
        valid = norm > 0
        if valid.any():
            z = centered[:, valid] / norm[valid]
            values = np.clip(z.T @ z, -1.0, 1.0)
            np.fill_diagonal(values, 1.0)
            matrix[np.ix_(valid, valid)] = values
    pairs = pd.DataFrame([
        {"unit_a": a, "unit_b": b, "pearson_r": matrix[i, j], "complete_bins": len(x)}
        for i, a in enumerate(binned.unit_ids) for j, b in enumerate(binned.unit_ids)
        if i < j
    ], columns=["unit_a", "unit_b", "pearson_r", "complete_bins"])
    return matrix, pairs


def cross_correlogram(recording, reference, target, windows, max_lag_ms=100, bin_ms=5):
    """Raw reference-target spike-pair counts within shared observation intervals.

    Lag is target timestamp minus reference timestamp. Zero-lag coincidences
    between distinct units count once per pair. No across-gap pairs, rate
    normalization, shift predictor, or edge correction is used.
    """
    if reference == target:
        raise ValueError("Choose two distinct neuronal units.")
    if reference not in recording.spikes or target not in recording.spikes:
        raise ValueError("A selected neuronal unit is not in this recording.")
    if not np.isfinite([max_lag_ms, bin_ms]).all() or not 0 < bin_ms <= max_lag_ms <= 1000:
        raise ValueError("Choose a positive lag and bin width (maximum lag 1000 ms).")
    n = int(np.ceil(max_lag_ms / bin_ms))
    if n > 2_000:
        raise ValueError("Too many lag bins; choose a larger bin width.")
    centers = np.arange(-n, n+1, dtype=float) * bin_ms
    counts = np.zeros(len(centers), dtype=np.int64)
    selected = intersect(windows, recording.support)
    if not len(selected):
        raise ValueError("No observed time in the selected intervals.")
    ref_parts = segments(recording.spikes[reference], selected)
    target_parts = segments(recording.spikes[target], selected)
    if max(sum(map(len, ref_parts)), sum(map(len, target_parts))) > MAX_SPIKES:
        raise ValueError("Too many spikes for this pair; select a shorter observation window.")
    # Preflight before materializing any differences.
    bounds, pair_total = [], 0
    lag_s = max_lag_ms / 1000.0
    for a, b in zip(ref_parts, target_parts):
        # Roundoff tolerance only at the requested lag boundary (1e-12 s).
        left = np.searchsorted(b, a - lag_s - 1e-12, side="left")
        right = np.searchsorted(b, a + lag_s + 1e-12, side="right")
        pair_total += int(np.sum(right-left))
        if pair_total > MAX_PAIRS:
            raise ValueError(f"Too many close spike pairs (maximum {MAX_PAIRS:,}); shorten the window or lag.")
        bounds.append((left, right))
    for a, b, (left, right) in zip(ref_parts, target_parts, bounds):
        for i in np.flatnonzero(right > left):
            d = (b[left[i]:right[i]] - a[i]) * 1000.0
            d = d[np.abs(d) <= max_lag_ms + 1e-9]
            offsets = (np.sign(d) * np.floor(np.abs(d)/bin_ms + .5 + 1e-10)).astype(int)
            np.add.at(counts, n + np.clip(offsets, -n, n), 1)
    return pd.DataFrame({"lag_ms": centers, "pair_count": counts})

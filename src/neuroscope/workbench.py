"""Numerical analyses shared by the demo and the NWB recording.

Times are seconds; all observation intervals are half-open [start, end).
No analysis joins spike pairs across gaps in observation.
"""
import ast
from dataclasses import dataclass
from typing import Hashable
import numpy as np
import pandas as pd

VERSION = "0.2.0"


def intervals(values):
    """Return the sorted union of valid, finite observation intervals."""
    arr = np.asarray(values, dtype=float).reshape(-1, 2)
    if not np.isfinite(arr).all() or np.any(arr[:, 1] <= arr[:, 0]):
        raise ValueError("Intervals must have finite, increasing bounds.")
    result = []
    for a, b in sorted(arr.tolist()):
        if result and a <= result[-1][1]:
            result[-1][1] = max(b, result[-1][1])
        else:
            result.append([a, b])
    return np.asarray(result, dtype=float).reshape(-1, 2)


def intersect(a, b):
    a, b = intervals(a), intervals(b)
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i, 0], b[j, 0]), min(a[i, 1], b[j, 1])
        if lo < hi:
            result.append((lo, hi))
        if a[i, 1] <= b[j, 1]:
            i += 1
        else:
            j += 1
    return intervals(result)


def exposure(windows):
    return float(np.diff(intervals(windows), axis=1).sum())


def timestamps(values):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not np.isfinite(arr).all() or np.any(np.diff(arr) < 0):
        raise ValueError("Spike timestamps must be a sorted, finite vector.")
    return arr


@dataclass
class Recording:
    name: str
    source: str
    support: np.ndarray
    epochs: list
    spikes: dict[Hashable, np.ndarray]
    locations: dict
    head_times: np.ndarray
    head_angles: np.ndarray
    head_support: np.ndarray

    def __post_init__(self):
        self.support = intervals(self.support)
        if not len(self.support) or not self.spikes:
            raise ValueError("Recording must contain observation time and units.")
        self.spikes = {key: timestamps(value) for key, value in self.spikes.items()}
        for label, start, end in self.epochs:
            intervals([(start, end)])
            if not isinstance(label, str):
                raise ValueError("Epoch labels must be strings.")
        self.head_times = np.asarray(self.head_times, dtype=float)
        self.head_angles = np.asarray(self.head_angles, dtype=float)
        self.head_support = intervals(self.head_support)
        if (self.head_times.ndim != 1 or self.head_angles.shape != self.head_times.shape
                or not np.isfinite(self.head_times).all()
                or np.any(np.diff(self.head_times) <= 0)):
            raise ValueError("Head direction must have matching, strictly increasing timestamps.")

    @property
    def phases(self):
        return sorted({label for label, _, _ in self.epochs
                       if len(self.phase(label))})

    def phase(self, label):
        return intersect([(a, b) for name, a, b in self.epochs if name == label],
                         self.support)


def segments(spike_times, windows):
    """Restrict one unit separately to each contiguous observation interval."""
    t = timestamps(spike_times)
    return [t[np.searchsorted(t, a, side="left"):np.searchsorted(t, b, side="left")]
            for a, b in intervals(windows)]


def raster(recording, unit_ids, start, duration):
    if not np.isfinite([start, duration]).all() or duration <= 0:
        raise ValueError("Choose a finite, positive recording window.")
    windows = [(start, start + duration)]
    if not np.isclose(exposure(intersect(windows, recording.support)), duration,
                      atol=1e-7, rtol=0):
        raise ValueError("The chosen window crosses a recording gap.")
    return {unit: segments(recording.spikes[unit], windows)[0] - start
            for unit in unit_ids}


def population_activity(relative_spikes, duration, bin_width=0.25):
    """Count all selected spikes in bins; retain the final partial bin."""
    if not np.isfinite([duration, bin_width]).all() or duration <= 0 or bin_width <= 0:
        raise ValueError("Duration and bin width must be positive.")
    if duration / bin_width > 100_000:
        raise ValueError("Too many bins; increase the bin width.")
    n = max(1, int(np.ceil(duration / bin_width - 1e-12)))
    edges = np.minimum(np.arange(n + 1) * bin_width, duration)
    edges[-1] = duration
    counts = np.zeros(n, dtype=np.int64)
    for values in relative_spikes.values():
        values = timestamps(values)
        values = values[(values >= 0) & (values < duration)]
        counts += np.histogram(values, bins=edges)[0]
    widths = np.diff(edges)
    return pd.DataFrame({"start_s": edges[:-1], "end_s": edges[1:],
                         "spike_count": counts,
                         "population_rate_hz": counts / widths})


def firing_rates(recording, unit_ids, phase_a="wake", phase_b="sleep"):
    """Mean rates = spike count / observed seconds, not elapsed clock span."""
    wa, wb = recording.phase(phase_a), recording.phase(phase_b)
    da, db = exposure(wa), exposure(wb)
    if da <= 0 or db <= 0:
        raise ValueError("Both phases need positive observed time.")
    rows = []
    for unit in unit_ids:
        ca = sum(map(len, segments(recording.spikes[unit], wa)))
        cb = sum(map(len, segments(recording.spikes[unit], wb)))
        rows.append(dict(unit_id=unit, location=recording.locations.get(unit, "unknown"),
                         phase_a=phase_a, phase_b=phase_b, count_a=ca, count_b=cb,
                         duration_a_s=da, duration_b_s=db, rate_a_hz=ca/da,
                         rate_b_hz=cb/db, difference_hz=ca/da-cb/db))
    return pd.DataFrame(rows)


def isi_ms(spike_times, windows):
    parts = [np.diff(t) * 1000 for t in segments(spike_times, windows)]
    return np.concatenate(parts) if parts else np.array([], dtype=float)


def unit_summary(spike_times, windows):
    duration = exposure(windows)
    if duration <= 0:
        raise ValueError("Observation time must be positive.")
    count = sum(map(len, segments(spike_times, windows)))
    isi = isi_ms(spike_times, windows)
    mean = float(isi.mean()) if isi.size else None
    return {"spike_count": count, "observed_seconds": duration,
            "mean_rate_hz": count/duration,
            "median_isi_ms": float(np.median(isi)) if isi.size else None,
            "isi_cv": float(isi.std()/mean) if isi.size >= 2 and mean and mean > 0 else None}


def autocorrelogram(spike_times, windows, max_lag_ms=100, bin_ms=5):
    """Raw directed spike-pair counts, excluding self-pairs, within intervals."""
    if (not np.isfinite([max_lag_ms, bin_ms]).all() or
            not 0 < bin_ms <= max_lag_ms <= 1000):
        raise ValueError("Choose a valid bin width and lag (at most 1000 ms).")
    # Center bins on zero; pairs beyond requested lag are excluded.
    n = int(np.ceil(max_lag_ms / bin_ms))
    centers = np.arange(-n, n+1, dtype=float)*bin_ms
    counts = np.zeros(len(centers), dtype=np.int64)
    for part in segments(spike_times, windows):
        if len(part) > 30_000:
            raise ValueError("Select a shorter interval for autocorrelation (max. 30,000 spikes).")
        stops = np.searchsorted(part, part+max_lag_ms/1000, side="right")
        if int(np.sum(stops - np.arange(len(part)) - 1)) > 2_000_000:
            raise ValueError("Too many close spike pairs; shorten the window or lag.")
        # Mirror positive pairs into negative lags and omit each spike's self-pair.
        for i, stop in enumerate(stops):
            d = (part[i+1:stop] - part[i])*1000
            d = d[d <= max_lag_ms + 1e-9]
            if d.size:
                # Round magnitude to the nearest bin; exact ties go away from zero.
                offset = np.minimum(n, np.floor(d/bin_ms+0.5).astype(int))
                counts += np.bincount(n+offset, minlength=len(centers))
                counts += np.bincount(n-offset, minlength=len(centers))
    return pd.DataFrame({"lag_ms": centers, "pair_count": counts})


def head_direction_tuning(recording, unit_ids, bins=36, phase="wake"):
    """Time-weighted occupancy and spike/occupancy rates (zero-order hold).

    Each angle is valid until the next sample, except gaps larger than three
    median sample periods. Samples outside behavioral/tracking coverage are ignored.
    Unobserved bins remain NaN; circular summaries are descriptive, not HD-cell tests.
    """
    if not isinstance(bins, int) or not 4 <= bins <= 360:
        raise ValueError("Angular bins must be an integer between 4 and 360.")
    t, a = recording.head_times, recording.head_angles
    if len(t) < 2:
        raise ValueError("No usable head-direction tracking.")
    period = float(np.median(np.diff(t)))
    valid = np.isfinite(a[:-1]) & (np.diff(t) <= 3*period)
    edges = np.linspace(0, 2*np.pi, bins+1)
    centers = (edges[:-1]+edges[1:])/2
    angles = np.mod(a[:-1], 2*np.pi)
    good = intersect(recording.phase(phase), recording.head_support)
    occupancy = np.zeros(bins)
    for lo, hi in good:
        w = np.maximum(0, np.minimum(t[1:], hi)-np.maximum(t[:-1], lo))
        occupancy += np.histogram(angles[valid], bins=edges, weights=w[valid])[0]
    if occupancy.sum() <= 0:
        raise ValueError("No tracked time overlaps the selected phase.")
    table = pd.DataFrame({"angle_rad": centers, "angle_deg": np.degrees(centers),
                          "occupancy_s": occupancy})
    summaries = []
    for unit in unit_ids:
        parts = segments(recording.spikes[unit], good)
        spikes = np.concatenate(parts) if parts else np.array([])
        idx = np.searchsorted(t, spikes, side="right")-1
        idx = idx[(idx >= 0) & (idx < len(valid))]
        idx = idx[valid[idx]]
        counts = np.histogram(angles[idx], bins=edges)[0]
        rates = np.divide(counts, occupancy, out=np.full(bins, np.nan), where=occupancy > 0)
        table[f"unit_{unit}_hz"] = rates
        finite = np.isfinite(rates)
        weights = rates[finite]
        preferred = strength = None
        if finite.sum() >= 2 and weights.sum() > 0:
            resultant = np.sum(weights*np.exp(1j*centers[finite]))/weights.sum()
            strength = float(abs(resultant))
            if strength > 1e-10:
                preferred = float(np.degrees(np.angle(resultant)) % 360)
        summaries.append({"unit_id": unit, "preferred_direction_deg": preferred,
                          "mean_resultant_length": strength,
                          "observed_bins": int(finite.sum()), "total_bins": bins,
                          "tracked_seconds": float(occupancy.sum())})
    return table, pd.DataFrame(summaries)


def normalize_epoch_tags(value):
    """Expand NWB tag arrays into individual labels, retaining multi-label epochs.

    NWB commonly stores epoch tags as lists or NumPy arrays. Some readers
    expose the list as a string representation. Decode only literal
    list/tuple representations; never execute or silently invent labels.
    """
    if isinstance(value, np.ndarray):
        return normalize_epoch_tags(value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(dict.fromkeys(label for item in value
                                  for label in normalize_epoch_tags(item)))
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        raise ValueError(f"Unsupported NWB epoch tag type: {type(value).__name__}")
    value = value.strip()
    if ((value.startswith("[") and value.endswith("]")) or
            (value.startswith("(") and value.endswith(")"))):
        if len(value) > 2048:
            raise ValueError("NWB epoch tag literal is too long.")
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError) as error:
            raise ValueError(f"Malformed NWB epoch tag: {value!r}") from error
        if not isinstance(parsed, (list, tuple)):
            raise ValueError("NWB epoch tag literal must represent a list or tuple.")
        return normalize_epoch_tags(parsed)
    if not value:
        return ()
    canonical = value.casefold()
    return (canonical if canonical in {"wake", "sleep"} else value,)


def from_nwb(path):
    """Materialize data while the original Pynapple NWB handle is open."""
    from .data_loader import open_dataset
    with open_dataset(path) as data:
        spikes, epochs, hd = data["units"], data["epochs"], data["ry"]
        mapping = {}
        try:
            for name, group in spikes.getby_category("location").items():
                for unit in group.keys():
                    mapping[unit] = str(name)
        except (KeyError, AttributeError, ValueError):
            pass
        to_intervals = lambda item: np.column_stack((item.start, item.end))
        return Recording(path.name, "Local NWB recording", to_intervals(spikes.time_support),
                         [(label, float(a), float(b)) for tag, a, b
                          in zip(epochs.tags, epochs.start, epochs.end)
                          for label in normalize_epoch_tags(tag)],
                         {u: np.asarray(spikes[u].index, dtype=float).copy() for u in spikes.keys()},
                         mapping, np.asarray(hd.index, dtype=float).copy(),
                         np.asarray(hd.values, dtype=float).reshape(-1).copy(),
                         to_intervals(hd.time_support))


def synthetic_recording(seed=2026):
    """Reproducible simulated point processes, explicitly not animal measurements."""
    rng = np.random.default_rng(seed)
    duration, dt = 600.0, 0.05
    times = np.arange(0, duration+dt/2, dt)
    angles = np.mod(0.35*times + 1.4*np.sin(times/11) + 0.5*np.sin(times/2.5), 2*np.pi)
    wake = (times[:-1] < 210) | ((times[:-1] >= 330) & (times[:-1] < 480))
    modulation = 0.8+0.2*np.sin(times[:-1]*2*np.pi/7)
    spikes, locations = {}, {}
    for unit in range(1, 19):
        base = rng.uniform(0.6, 3.2)
        preferred = rng.uniform(0, 2*np.pi)
        direction = np.exp(1.35*(np.cos(angles[:-1]-preferred)-1))
        rate = np.where(wake, base+7*direction if unit <= 12 else base*1.6,
                        base*0.55)*modulation
        indices = np.repeat(np.arange(len(rate)), rng.poisson(rate*dt))
        spikes[unit] = np.sort(times[indices]+rng.uniform(0, dt, len(indices)))
        locations[unit] = "adn (simulated)" if unit <= 12 else "other (simulated)"
    return Recording("Synthetic demonstration", "Simulated · not experimental data",
                     np.array([[0, duration]]),
                     [("wake", 0, 210), ("sleep", 210, 330),
                      ("wake", 330, 480), ("sleep", 480, duration)],
                     spikes, locations, times, angles, np.array([[0, duration]]))

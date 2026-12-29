"""Paper-style scientific figures for the new workbench."""
import matplotlib.pyplot as plt
import numpy as np
from .workbench import intersect
from .workbench_comparison import phase_palette, rate_scale, CORAL, GRAPHITE

PAPER = "#fafaf9"
INK = "#292b2d"
DARK = "#4b5052"
ACCENT = "#b84d47"
MUTED = "#5b6265"
RULE = "#dfe2e2"
WAKE = "#e38d86"
SLEEP = "#7f8587"


def _fig(size, polar=False):
    fig, ax = plt.subplots(figsize=size, subplot_kw={"projection": "polar"} if polar else {})
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.tick_params(colors=INK, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    for spine in ax.spines.values():
        spine.set_color("#bfc4c5")
        spine.set_linewidth(.65)
    ax.grid(color=RULE, linewidth=.55, alpha=.85)
    ax.set_axisbelow(True)
    return fig, ax


def plot_timeline(recording, selection=None):
    fig, ax = _fig((11, 1.6))
    for label, a, b in recording.epochs:
        coverage = intersect([(a,b)], recording.support)
        if not len(coverage):
            continue
        ax.broken_barh([(lo, hi-lo) for lo,hi in coverage], (.18, .64),
                       facecolors=WAKE if label=="wake" else SLEEP if label=="sleep" else "#d4d7d8",
                       edgecolors=PAPER, linewidth=.65)
    if selection:
        a, b = selection
        ax.axvspan(a, b, color=DARK, alpha=.19)
        ax.axvline(a, color=INK, lw=1.5)
        ax.axvline(b, color=INK, lw=.9)
    start, end = recording.support[0, 0], recording.support[-1, 1]
    ax.set(xlim=(start,end), ylim=(0,1), yticks=[], xlabel="Recording time (s)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(pad=.7)
    return fig


def plot_raster_and_activity(data, duration, activity):
    fig, ax = plt.subplots(2, 1, figsize=(11, min(9, max(5, 3.4+len(data)*.09))),
                           gridspec_kw={"height_ratios":[3,1]}, sharex=True)
    fig.patch.set_facecolor(PAPER)
    for part in ax:
        part.set_facecolor(PAPER)
        part.tick_params(colors=INK, labelsize=9)
        part.xaxis.label.set_color(INK)
        part.yaxis.label.set_color(INK)
        part.grid(color=RULE, linewidth=.55)
        part.set_axisbelow(True)
        for spine in part.spines.values():
            spine.set_color("#bfc4c5")
            spine.set_linewidth(.65)
    positions = np.arange(len(data))
    ax[0].eventplot(list(data.values()), lineoffsets=positions, linelengths=.8,
                    linewidths=.85, colors=ACCENT)
    step = max(1, int(np.ceil(len(data)/20)))
    ax[0].set(yticks=positions[::step], yticklabels=list(data)[::step],
              ylim=(-.6,len(data)-.4), ylabel="Unit ID")
    ax[0].set_title("Spike raster", loc="left", color=INK, fontweight="bold")
    edges = np.r_[activity["start_s"].to_numpy(), activity["end_s"].iloc[-1]]
    ax[1].stairs(activity["spike_count"], edges, color=DARK, linewidth=1.4)
    ax[1].set(xlim=(0,duration), ylim=(0,None), xlabel="Time within window (s)", ylabel="Spikes / bin")
    ax[1].set_title("Population activity", loc="left", color=INK, fontweight="bold")
    fig.tight_layout(pad=.9)
    return fig


def plot_rates(results):
    """Publication-friendly dumbbell plot in the same row order as the UI."""
    fig, ax = _fig((10, max(3.2, 1.8 + .26*len(results))))
    y = np.arange(len(results))
    a, b = results.iloc[0][["phase_a", "phase_b"]]
    colors = {"coral": CORAL, "graphite": GRAPHITE}
    ca, cb = (colors[name] for name in phase_palette(a, b))
    for index in y[1::2]:
        ax.axhspan(index-.5, index+.5, color="#EEF0F0", zorder=0)
    ax.hlines(y, results.rate_a_hz, results.rate_b_hz, color="#969A9B", lw=1.15, zorder=2)
    ax.scatter(results.rate_a_hz, y, color=ca, s=35, zorder=3, label=str(a).capitalize())
    ax.scatter(results.rate_b_hz, y, color=cb, s=35, zorder=3, label=str(b).capitalize())
    ticks = rate_scale(results)
    ax.set(yticks=y, yticklabels=results.unit_id, ylim=(len(results)-.5,-.5),
           xlim=(0,ticks[-1]), xticks=ticks, xlabel="Mean firing rate (Hz)", ylabel="Unit ID")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1,1.01),
              labelcolor=INK, ncol=2)
    fig.tight_layout()
    return fig


def plot_direction(table, units):
    fig, axes = plt.subplots(1,len(units),figsize=(3.6*len(units),3.7),
                             subplot_kw={"projection":"polar"},squeeze=False)
    fig.patch.set_facecolor(PAPER)
    angles = table.angle_rad.to_numpy()
    a = np.r_[angles,angles[0]+2*np.pi]
    values = table[[f"unit_{u}_hz" for u in units]].to_numpy()
    finite = values[np.isfinite(values)]
    max_rate = max(float(finite.max()) if finite.size else 0, .1)
    for ax, unit in zip(axes[0], units):
        ax.set_facecolor(PAPER)
        ax.tick_params(colors=INK,labelsize=8)
        ax.grid(color=RULE)
        rates = table[f"unit_{unit}_hz"].to_numpy()
        ax.plot(a,np.r_[rates,rates[0]],color=ACCENT,linewidth=1.8)
        ax.set_ylim(0,max_rate*1.08)
        ax.set_title(f"Unit {unit} · Hz",color=INK,pad=14)
    fig.tight_layout()
    return fig


def plot_occupancy(table):
    fig, ax = _fig((10,2.4))
    width = 360/len(table)
    ax.bar(table.angle_deg,table.occupancy_s,width=width*.92,color=WAKE)
    ax.set(xlim=(0,360),xticks=np.arange(0,361,60),xlabel="Head direction (degrees)",
           ylabel="Observed time (s)")
    fig.tight_layout()
    return fig


def plot_unit(isi, acg):
    fig, ax = plt.subplots(1,2,figsize=(11,3.8))
    fig.patch.set_facecolor(PAPER)
    for p in ax:
        p.set_facecolor(PAPER)
        p.tick_params(colors=INK,labelsize=9)
        p.xaxis.label.set_color(INK)
        p.yaxis.label.set_color(INK)
        p.grid(color=RULE,linewidth=.55)
        p.set_axisbelow(True)
        for spine in p.spines.values():
            spine.set_color("#bfc4c5")
    if len(isi):
        ax[0].hist(isi,bins=min(50,max(6,int(np.sqrt(len(isi))))),color=DARK)
    else:
        ax[0].text(.5,.5,"Not enough spikes",ha="center",va="center",transform=ax[0].transAxes,color=MUTED)
    ax[0].set(xlabel="Interval (ms)",ylabel="Count",title="Interspike intervals")
    width = acg.lag_ms.iloc[1]-acg.lag_ms.iloc[0]
    ax[1].bar(acg.lag_ms,acg.pair_count,width=width*.92,color=ACCENT)
    ax[1].axvline(0,color=INK,lw=.6)
    ax[1].set(xlabel="Lag (ms)",ylabel="Directed spike pairs",title="Autocorrelogram")
    fig.tight_layout()
    return fig

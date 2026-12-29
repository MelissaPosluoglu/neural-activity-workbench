"""Paper-style scientific figures for the new workbench."""
import matplotlib.pyplot as plt
import numpy as np
from .workbench import intersect

PAPER = "#faf7f0"
INK = "#35283d"
PLUM = "#66356f"
ORANGE = "#b56538"
MUTED = "#776c7e"
RULE = "#e2d9e3"
WAKE = "#cfb3d5"
SLEEP = "#edd1af"


def _fig(size, polar=False):
    fig, ax = plt.subplots(figsize=size, subplot_kw={"projection": "polar"} if polar else {})
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.tick_params(colors=INK, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    for spine in ax.spines.values():
        spine.set_color("#b6a8b7")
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
                       facecolors=WAKE if label=="wake" else SLEEP if label=="sleep" else "#dad6d0",
                       edgecolors=PAPER, linewidth=.65)
    if selection:
        a, b = selection
        ax.axvspan(a, b, color=PLUM, alpha=.25)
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
            spine.set_color("#b6a8b7")
            spine.set_linewidth(.65)
    positions = np.arange(len(data))
    ax[0].eventplot(list(data.values()), lineoffsets=positions, linelengths=.8,
                    linewidths=.7, colors=PLUM)
    step = max(1, int(np.ceil(len(data)/20)))
    ax[0].set(yticks=positions[::step], yticklabels=list(data)[::step],
              ylim=(-.6,len(data)-.4), ylabel="Unit ID")
    ax[0].set_title("Spike raster", loc="left", color=INK, fontweight="bold")
    edges = np.r_[activity["start_s"].to_numpy(), activity["end_s"].iloc[-1]]
    ax[1].stairs(activity["spike_count"], edges, color=ORANGE, linewidth=1.4)
    ax[1].set(xlim=(0,duration), ylim=(0,None), xlabel="Time within window (s)", ylabel="Spikes / bin")
    ax[1].set_title("Population activity", loc="left", color=INK, fontweight="bold")
    fig.tight_layout(pad=.9)
    return fig


def plot_rates(results):
    fig, ax = _fig((11, 4.1))
    x = np.arange(len(results))
    a, b = results.iloc[0][["phase_a", "phase_b"]]
    ax.bar(x-.2, results.rate_a_hz, width=.4, color=PLUM, label=a.capitalize())
    ax.bar(x+.2, results.rate_b_hz, width=.4, color=ORANGE, label=b.capitalize())
    step = max(1, int(np.ceil(len(x)/24)))
    ax.set(xticks=x[::step], xticklabels=results.unit_id.iloc[::step],
           xlabel="Unit ID", ylabel="Mean firing rate (Hz)")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK, ncol=2)
    ax.grid(axis="x", visible=False)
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
        ax.plot(a,np.r_[rates,rates[0]],color=PLUM,linewidth=1.8)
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
            spine.set_color("#b6a8b7")
    if len(isi):
        ax[0].hist(isi,bins=min(50,max(6,int(np.sqrt(len(isi))))),color=PLUM)
    else:
        ax[0].text(.5,.5,"Not enough spikes",ha="center",va="center",transform=ax[0].transAxes,color=MUTED)
    ax[0].set(xlabel="Interval (ms)",ylabel="Count",title="Interspike intervals")
    width = acg.lag_ms.iloc[1]-acg.lag_ms.iloc[0]
    ax[1].bar(acg.lag_ms,acg.pair_count,width=width*.92,color=ORANGE)
    ax[1].axvline(0,color=INK,lw=.6)
    ax[1].set(xlabel="Lag (ms)",ylabel="Directed spike pairs",title="Autocorrelogram")
    fig.tight_layout()
    return fig

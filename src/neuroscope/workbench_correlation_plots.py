"""Coral/ceramic figures for the correlation workspace."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

PAPER = "#FAFAF9"
INK = "#292B2D"
CORAL = "#B84D47"
GRAPHITE = "#4B5052"
RULE = "#DDE0E1"


def plot_correlation_matrix(matrix, unit_ids):
    """Fixed [-1, 1] scale; undefined estimates have a separate grey color."""
    matrix = np.asarray(matrix, dtype=float)
    units = list(unit_ids)
    size = max(4.5, min(7.5, 2.8 + .37*len(units)))
    fig, ax = plt.subplots(figsize=(size, size*.92))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    cmap = LinearSegmentedColormap.from_list("coral_correlation",
                                             [GRAPHITE, PAPER, CORAL])
    cmap = cmap.with_extremes(bad="#D0D4D5")
    img = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    labels = [str(u) for u in units]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, labelsize=9, colors=INK)
    ax.set_xlabel("Neuronal unit", color=INK)
    ax.set_ylabel("Neuronal unit", color=INK)
    ax.set_xticks(np.arange(-.5,len(labels),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(labels),1),minor=True)
    ax.grid(which="minor",color=PAPER,linewidth=1)
    ax.tick_params(which="minor",bottom=False,left=False)
    for spine in ax.spines.values():
        spine.set_color("#BFC4C5")
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = matrix[i,j]
            # Always mark undefined estimates, even when a large matrix
            # suppresses numeric labels. Grey also encodes negative r.
            if not np.isfinite(value):
                ax.text(j,i,"—",ha="center",va="center",fontsize=8,color=INK)
            elif len(labels) <= 10:
                rgb=np.array(cmap((value+1)/2)[:3])
                linear=np.where(rgb <= .04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                luminance=float(linear @ np.array([.2126,.7152,.0722]))
                color="#FFFFFF" if luminance < .179 else "#141617"
                ax.text(j,i,f"{value:.2f}",ha="center",va="center",fontsize=8,color=color)
    bar = fig.colorbar(img,ax=ax,shrink=.83,pad=.055,ticks=[-1,-.5,0,.5,1])
    bar.set_label("Pearson r",color=INK,fontsize=9)
    bar.ax.tick_params(labelsize=8,colors=INK)
    fig.tight_layout(pad=1)
    return fig


def plot_cross_correlogram(table, reference, target):
    """Raw directed counts on a zero-centered lag axis."""
    fig, ax = plt.subplots(figsize=(6.3,4.0))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    lag = table.lag_ms.to_numpy()
    width = lag[1]-lag[0]
    colors = [GRAPHITE if x < 0 else CORAL if x > 0 else "#E38D86" for x in lag]
    ax.bar(lag,table.pair_count,width=width*.9,color=colors)
    ax.axvline(0,color=INK,lw=1,ls="--")
    ax.set(xlabel=f"Lag (ms) · Unit {target} relative to Unit {reference}",
           ylabel="Raw spike-pair count",ylim=(0,None))
    ax.tick_params(colors=INK,labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.grid(axis="y",color=RULE,linewidth=.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#BFC4C5")
    fig.tight_layout(pad=1)
    return fig

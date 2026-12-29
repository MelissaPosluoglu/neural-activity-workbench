"""Neural Activity Workbench — interactive exploratory research software."""
from pathlib import Path
from io import BytesIO
from html import escape
from base64 import b64encode
import json
import zipfile
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
# Streamlit Cloud installs requirements.txt, not necessarily the local package.
# Resolve the tracked source package explicitly so the demo also starts there.
sys.path.insert(0, str(ROOT / "src"))

from neuroscope.workbench import (
    VERSION, exposure, segments, raster, population_activity, firing_rates,
    synthetic_recording, from_nwb, isi_ms, unit_summary, autocorrelogram,
    head_direction_tuning,
)
from neuroscope.workbench_tables import styled_table
from neuroscope.workbench_correlations import (
    binned_spike_counts, spike_count_correlations, cross_correlogram, MAX_UNITS,
)
from neuroscope.workbench_correlation_plots import plot_correlation_matrix, plot_cross_correlogram
from neuroscope.workbench_comparison import comparison_html
from neuroscope.workbench_plots import (
    plot_timeline, plot_raster_and_activity, plot_rates, plot_direction,
    plot_occupancy, plot_unit,
)

st.set_page_config(page_title="Neural Activity Workbench", page_icon="∿", layout="wide")
DATA = ROOT / "data" / "raw" / "Mouse32-140822.nwb"
# Style the actual Streamlit containers; no JavaScript or overlay hiding.
style = (ROOT / "assets" / "workbench.css").read_text(encoding="utf-8")
# Embed the locally bundled, OFL-licensed font so the deployed demo
# needs no third-party font service and keeps consistent typography.
fonts = []
for weight, filename in ((400, "Oswald_400Regular.ttf"), (700, "Oswald_700Bold.ttf")):
    font_file = ROOT / "assets" / "fonts" / filename
    if font_file.is_file():
        encoded = b64encode(font_file.read_bytes()).decode("ascii")
        fonts.append(f'@font-face{{font-family:"Workbench Oswald";font-style:normal;'
                     f'font-weight:{weight};font-display:swap;'
                     f'src:url(data:font/ttf;base64,{encoded}) format("truetype");}}')
st.markdown(f"<style>{''.join(fonts)}{style}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=2)
def load_demo():
    return synthetic_recording()


@st.cache_data(show_spinner=False, max_entries=2)
def load_local(path, modified_ns, size):
    # The file signature invalidates cached data if the local recording changes.
    return from_nwb(Path(path))


def figure_bytes(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    return buf.getvalue()


def show_figure(fig):
    try:
        png = figure_bytes(fig)
        st.image(png, width="stretch")
        return png
    finally:
        plt.close(fig)


def show_table(frame, *, identifiers=(), emphasis=(), phase_columns=(), signed=(), formats=None):
    # Native data grid retains sorting, resizing, scrolling and numeric types.
    try:
        grid = styled_table(frame, identifiers=identifiers, emphasis=emphasis,
                            phase_columns=phase_columns, signed=signed, formats=formats)
    except ImportError:
        # Keep analyses readable even if pandas' optional Jinja2 dependency
        # is absent. Streamlit's standard installation includes it via Altair.
        grid = frame
    st.dataframe(grid, hide_index=True, width="stretch", row_height=34, height="auto")


def csv_bytes(frame):
    # Escape spreadsheet formulas in text fields, not numeric measurements.
    safe = frame.copy()
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(lambda v: "'" + v if isinstance(v, str) and
                                 v.lstrip().startswith(("=", "+", "-", "@")) else v)
    return safe.to_csv(index=False).encode("utf-8")


def export_bundle(recording, name, data, params, figures=None):
    """Provide the figure, numeric results and analysis settings together."""
    output = BytesIO()
    metadata = dict(software="Neural Activity Workbench", version=VERSION,
                    dataset=recording.name, source=recording.source,
                    analysis=name, observation_convention="half-open [start, end), seconds",
                    parameters=params)
    if recording.name == "Synthetic demonstration":
        metadata["simulation_seed"] = 2026
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("analysis.json", json.dumps(metadata, indent=2, default=str, allow_nan=False))
        for filename, frame in data.items():
            bundle.writestr(filename, csv_bytes(frame))
        for filename, png in (figures or {}).items():
            bundle.writestr(filename, png)
    with st.container(key="naw_export"):
        st.download_button("Download research bundle (ZIP)", output.getvalue(),
                           f"{name}.zip", "application/zip", key=f"bundle_{name}")


def download_figure(png, filename, target=st):
    target.download_button("Download figure (PNG)", png, filename, "image/png", key=filename)


def units_control(recording, key):
    units = list(recording.spikes)
    all_units = st.checkbox("All neuronal units", value=True, key=key+"_all")
    if all_units:
        return units
    return st.multiselect("Selected units", units, default=units[:min(8,len(units))],
                          key=key+"_selected", format_func=lambda u: f"Unit {u}")


def format_interval(a,b):
    return f"{a:,.2f} – {b:,.2f} s"


def window_control(recording, key, max_window=120.0):
    phases = recording.phases
    if not phases:
        st.info("No labeled behavioral phases overlap the recording.")
        st.stop()
    phase = st.radio("Behavioral phase", phases,
                     index=phases.index("wake") if "wake" in phases else 0,
                     horizontal=True, key=key+"_phase", format_func=str.capitalize)
    windows = recording.phase(phase)
    idx = st.selectbox("Recording interval", range(len(windows)),
                       format_func=lambda i: format_interval(*windows[i]),
                       key=key+"_"+phase+"_interval")
    a,b = map(float,windows[idx])
    span = b-a
    max_duration = min(max_window, span)
    if max_duration <= 1.0:
        duration = max_duration
        st.caption(f"Window duration: {duration:.4f} s")
    else:
        duration = st.number_input("Window duration (s)", min_value=min(1.,max_duration),
                                   max_value=max_duration, value=min(30.,max_duration),
                                   step=min(1.,max_duration), key=f"{key}_{phase}_{idx}_duration")
    limit = max(0., span-duration)
    if limit <= 1e-8:
        offset = 0.
        st.caption("Start offset: 0 s")
    else:
        offset = st.number_input("Start offset (s)", min_value=0., max_value=limit,
                                 value=0., step=min(1.,limit),
                                 key=f"{key}_{phase}_{idx}_{duration:g}_offset")
    return phase, a+float(offset), float(duration)


def header(recording, title, description=None):
    with st.container(key="naw_heading"):
        st.title(title)
        seconds = exposure(recording.support)
        elapsed = f"{seconds/3600:,.2f} h" if seconds >= 3600 else f"{seconds/60:,.2f} min"
        st.caption(f"{recording.name}  ·  {len(recording.spikes)} units  ·  {elapsed} observed")
        if description:
            st.markdown(description)


def provenance(recording):
    if recording.name == "Synthetic demonstration":
        st.markdown('<div class="naw-source" role="note"><strong>Simulation mode</strong> · Simulated spike trains; not experimental or clinical measurements.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="naw-source naw-source-local" role="note"><strong>Local NWB recording</strong> · Analysis of the original recording on this device.</div>',
                    unsafe_allow_html=True)


def summary_list(summary):
    rows = ''.join(f'<div><dt>{escape(str(label))}</dt><dd>{escape(str(value))}</dd></div>'
                   for label, value in summary.itertuples(index=False, name=None))
    st.markdown('<dl class="naw-summary-list">' + rows + '</dl>', unsafe_allow_html=True)


def timeline(recording, selected=None):
    st.subheader("Recording timeline")
    legend = (
        '<div class="naw-legend" aria-label="Behavioral phase colors">'
        '<span><i class="naw-wake"></i>Wake</span>'
        '<span><i class="naw-sleep"></i>Sleep</span>'
        '<span><i class="naw-other"></i>Other</span>'
    )
    if selected:
        legend += '<span><i class="naw-window"></i>Selected window</span>'
    st.markdown(legend + '</div>', unsafe_allow_html=True)
    show_figure(plot_timeline(recording, selected))


def dataset_page(recording):
    controls, main = st.columns([1.13, 4.25], gap="medium")
    phase_table = pd.DataFrame([{"phase":p,"intervals":len(recording.phase(p)),
                               "observed_seconds":exposure(recording.phase(p))}
                              for p in recording.phases],
                              columns=["phase","intervals","observed_seconds"])
    unit_table = pd.DataFrame([{"unit_id":u,"location":recording.locations.get(u,"unknown"),
                             "spike_count":sum(len(x) for x in segments(t,recording.support))}
                             for u,t in recording.spikes.items()])
    with controls, st.container(key="naw_controls"):
        header(recording, "Dataset explorer")
        st.subheader("Recording summary")
        summary = pd.DataFrame([
            ("Source",recording.source),
            ("Observed time (s)",f"{exposure(recording.support):,.2f}"),
            ("Coverage intervals",str(len(recording.support))),
            ("Tracked head-direction samples",f"{len(recording.head_times):,}")
        ], columns=["Field","Value"])
        summary_list(summary)
        if not DATA.is_file():
            with st.expander("Original recording setup"):
                st.markdown("[Dataset source (Pynapple tutorial)](https://pynapple.org/examples/tutorial_HD_dataset.html)")
                st.code("data/raw/Mouse32-140822.nwb",language=None)
                st.caption("Place the file there and restart the app. No file is downloaded or uploaded automatically.")
    with main, st.container(key="naw_results"):
        provenance(recording)
        timeline(recording)
        st.subheader("Behavioral phases")
        show_table(phase_table.rename(columns={"phase":"Phase","intervals":"Intervals",
                           "observed_seconds":"Observed time (s)"}),
                   identifiers=("Phase",), phase_columns=("Phase",),
                   formats={"Intervals":"{:,.0f}", "Observed time (s)":"{:,.2f}"})
        st.caption("Durations are intersected with observed recording time; overlapping phase labels are not assumed independent.")
        st.subheader("Unit inventory")
        show_table(unit_table.rename(columns={"unit_id":"Unit","location":"Location",
                     "spike_count":"Spikes in recording"}), identifiers=("Unit",),
                   emphasis=("Spikes in recording",),
                   formats={"Spikes in recording":"{:,.0f}"})
        export_bundle(recording,"dataset_inventory",{"units.csv":unit_table,"phases.csv":phase_table},
                      {"scope":"complete recording"})

def raster_page(recording):
    controls, main = st.columns([1.13,4.25],gap="medium")
    with controls, st.container(key="naw_controls"):
        header(recording,"Spike train explorer")
        phase,start,duration=window_control(recording,"raster")
        st.divider()
        unit_ids=units_control(recording,"raster")
        width=st.selectbox("Population bin width",[0.1,0.25,0.5,1.0],index=1,
                           format_func=lambda x:f"{x:g} s")
        download_slot = st.empty()
    with main, st.container(key="naw_results"):
        provenance(recording)
        timeline(recording,(start,start+duration))
        if not unit_ids:
            st.info("Select at least one neuronal unit.")
            return
        data=raster(recording,unit_ids,start,duration)
        activity=population_activity(data,duration,width)
        png=show_figure(plot_raster_and_activity(data,duration,activity))
        st.caption(f"Window starts {start:,.3f} s · {duration:,.3f} s duration · "
                   f"{len(unit_ids)} units · {int(activity.spike_count.sum()):,} spikes")
        download_figure(png,"spike_raster.png",download_slot)
        spike_table=pd.DataFrame([(u,float(t)) for u,ts in data.items() for t in ts],
                                 columns=["unit_id","relative_time_s"])
        export_bundle(recording,"spike_window",{"spikes.csv":spike_table,"population.csv":activity},
                      {"phase":phase,"start_s":start,"duration_s":duration,
                       "bin_width_s":width,"unit_ids":unit_ids},{"spike_raster.png":png})


def rates_page(recording):
    controls,main=st.columns([1.13,4.25],gap="medium")
    with controls, st.container(key="naw_controls"):
        header(recording,"Firing rate comparison")
        if len(recording.phases)<2:
            st.info("At least two behavioral phases are required.")
            return
        a=st.selectbox("Phase A",recording.phases,index=recording.phases.index("wake")
                       if "wake" in recording.phases else 0)
        others=[p for p in recording.phases if p!=a]
        b=st.selectbox("Phase B",others,index=others.index("sleep") if "sleep" in others else 0)
        unit_ids=units_control(recording,"rates")
        order=st.selectbox("Sort by",["Unit ID","Rate difference","Phase A rate","Phase B rate",
                                     "Phase A spikes","Phase B spikes","Location"])
        download_slot = st.empty()
    with main, st.container(key="naw_results"):
        provenance(recording)
        if not unit_ids:
            st.info("Select at least one neuronal unit.")
            return
        results=firing_rates(recording,unit_ids,a,b)
        sort_fields={"Unit ID":"unit_id","Rate difference":"difference_hz",
                     "Phase A rate":"rate_a_hz","Phase B rate":"rate_b_hz",
                     "Phase A spikes":"count_a","Phase B spikes":"count_b","Location":"location"}
        results=results.sort_values(sort_fields[order],
                                    ascending=order in ("Unit ID","Location"),kind="stable")
        # A single table guarantees that the plotted unit and numerical row stay aligned.
        st.markdown(comparison_html(results,a,b), unsafe_allow_html=True)
        fig = plot_rates(results)
        try:
            png = figure_bytes(fig)
        finally:
            plt.close(fig)
        download_figure(png,"firing_rates.png",download_slot)
        st.caption(f"{a.capitalize()} observed: {results.duration_a_s.iloc[0]:,.2f} s · "
                   f"{b.capitalize()} observed: {results.duration_b_s.iloc[0]:,.2f} s · "
                   "Descriptive estimates, not significance tests.")
        st.caption("Δ = Phase A − Phase B. Bar length represents the difference magnitude relative to the displayed units.")
        with st.expander("Interactive data grid · sort or resize individual columns"):
            visible = results[["unit_id","location","count_a","count_b","rate_a_hz",
                               "rate_b_hz","difference_hz"]].rename(columns={
                               "unit_id":"Unit","location":"Location",
                               "count_a":f"{a.capitalize()} spikes","count_b":f"{b.capitalize()} spikes",
                               "rate_a_hz":f"{a.capitalize()} (Hz)","rate_b_hz":f"{b.capitalize()} (Hz)",
                               "difference_hz":"Difference (Hz)"})
            show_table(visible, identifiers=("Unit",), signed=("Difference (Hz)",),
                       formats={f"{a.capitalize()} spikes":"{:,.0f}",
                                f"{b.capitalize()} spikes":"{:,.0f}",
                                f"{a.capitalize()} (Hz)":"{:.3f}",
                                f"{b.capitalize()} (Hz)":"{:.3f}",
                                "Difference (Hz)":"{:+.3f}"})
        export_bundle(recording,"firing_rates",{"firing_rates.csv":results},
                      {"phase_a":a,"phase_b":b,"unit_ids":unit_ids,"sort":order},
                      {"firing_rates.png":png})

def direction_page(recording):
    controls,main=st.columns([1.13,4.25],gap="medium")
    with controls, st.container(key="naw_controls"):
        header(recording,"Head-direction analysis")
        if not recording.phases:
            st.info("No recorded behavioral phases.")
            return
        phase=st.selectbox("Behavioral phase",recording.phases,index=recording.phases.index("wake")
                           if "wake" in recording.phases else 0,key="hd_phase")
        locations=sorted({recording.locations.get(u,"unknown") for u in recording.spikes})
        region=st.selectbox("Unit location",["All locations"]+locations,
                           index=next((i+1 for i,name in enumerate(locations) if name.lower().startswith("adn")),0))
        choices=[u for u in recording.spikes if region=="All locations"
                 or recording.locations.get(u,"unknown")==region]
        selected=st.multiselect("Neuronal units",choices,default=choices[:min(3,len(choices))],
                                max_selections=4,key="hd_units_"+region)
        bins=st.select_slider("Angular bins",options=[12,24,36,60,90,120],value=36)
        download_slot = st.empty()
    with main, st.container(key="naw_results"):
        provenance(recording)
        if not selected:
            st.info("Select at least one neuronal unit.")
            return
        table,summary=head_direction_tuning(recording,selected,bins,phase)
        st.subheader("Polar tuning curves")
        png1=show_figure(plot_direction(table,selected))
        st.subheader("Angular occupancy")
        png2=show_figure(plot_occupancy(table))
        st.subheader("Descriptive circular measurements")
        visible = summary.rename(columns={"unit_id":"Unit","preferred_direction_deg":"Preferred angle (°)",
                            "mean_resultant_length":"Resultant length","observed_bins":"Observed bins",
                            "total_bins":"Total bins","tracked_seconds":"Tracked time (s)"})
        show_table(visible, identifiers=("Unit",),
                   emphasis=("Preferred angle (°)", "Resultant length"),
                   formats={"Preferred angle (°)":"{:.1f}", "Resultant length":"{:.3f}",
                            "Observed bins":"{:,.0f}", "Total bins":"{:,.0f}",
                            "Tracked time (s)":"{:,.2f}"})
        st.caption("Unobserved angular bins have no rate estimate. Preferred direction and mean resultant length "
                   "are descriptive, rate-weighted circular measures, not validated head-direction-cell classifications.")
        download_figure(png1,"head_direction.png",download_slot)
        export_bundle(recording,"head_direction",{"angular_tuning.csv":table,"circular_summary.csv":summary},
                      {"phase":phase,"angular_bins":bins,"unit_ids":selected,
                       "tracking":"zero-order hold; omit gaps > 3 median sample periods"},
                      {"head_direction.png":png1,"occupancy.png":png2})


def unit_page(recording):
    controls,main=st.columns([1.13,4.25],gap="medium")
    with controls, st.container(key="naw_controls"):
        header(recording,"Neuronal unit explorer")
        unit=st.selectbox("Neuronal unit",list(recording.spikes),format_func=lambda u:f"Unit {u}")
        phase,start,duration=window_control(recording,"unit")
        lag=st.select_slider("Maximum lag (ms)",options=[25,50,100,200],value=100)
        width=st.select_slider("Lag bin width (ms)",options=[1,2,5,10],value=5)
        download_slot = st.empty()
    with main, st.container(key="naw_results"):
        provenance(recording)
        windows=[(start,start+duration)]
        t=recording.spikes[unit]
        summary=unit_summary(t,windows)
        isi=isi_ms(t,windows)
        acg=autocorrelogram(t,windows,lag,width)
        st.subheader(f"Unit {unit} · {recording.locations.get(unit,'unknown')}")
        st.caption(f"{summary['spike_count']:,} spikes · {summary['mean_rate_hz']:.3f} Hz · "
                   f"{duration:.3f} s selected window")
        png=show_figure(plot_unit(isi,acg))
        visible = pd.DataFrame([summary]).rename(columns={"spike_count":"Spikes",
                            "observed_seconds":"Observed time (s)","mean_rate_hz":"Mean rate (Hz)",
                            "median_isi_ms":"Median ISI (ms)","isi_cv":"ISI CV"})
        show_table(visible, emphasis=("Mean rate (Hz)",),
                   formats={"Spikes":"{:,.0f}", "Observed time (s)":"{:,.2f}",
                            "Mean rate (Hz)":"{:.3f}", "Median ISI (ms)":"{:.3f}", "ISI CV":"{:.3f}"})
        st.caption("Self-pairs are excluded; lag counts are raw, not rate-normalized. "
                   "ISI statistics omit intervals across recording gaps. Neither measurement establishes cell type.")
        download_figure(png,"unit_spike_timing.png",download_slot)
        export_bundle(recording,"unit_spike_timing",{"isi.csv":pd.DataFrame({"isi_ms":isi}),
                      "autocorrelogram.csv":acg,"unit_summary.csv":pd.DataFrame([summary])},
                      {"phase":phase,"unit_id":unit,"start_s":start,"duration_s":duration,
                       "max_lag_ms":lag,"lag_bin_ms":width},{"unit_spike_timing.png":png})


def correlation_page(recording):
    """Compare synchronous binned counts and within-interval spike timing."""
    controls, main = st.columns([1.13,4.25], gap="medium")
    with controls, st.container(key="naw_controls"):
        header(recording, "Neural correlation explorer")
        if not recording.phases or len(recording.spikes) < 2:
            st.info("At least two neuronal units and one observed behavioral phase are required.")
            return
        scope = st.radio("Analysis scope", ["Selected window", "Entire behavioral phase"],
                         key="corr_scope")
        if scope == "Selected window":
            phase, start, duration = window_control(recording,"corr",max_window=120.0)
            windows = [[start, start+duration]]
        else:
            phase = st.selectbox("Behavioral phase",recording.phases,
                                 index=recording.phases.index("wake") if "wake" in recording.phases else 0,
                                 key="corr_full_phase")
            windows = recording.phase(phase).tolist()
        st.divider()
        units = list(recording.spikes)
        chosen = st.multiselect("Neuronal units",units,default=units[:min(8,len(units))],
                                max_selections=MAX_UNITS,format_func=lambda u:f"Unit {u}",key="corr_units")
        bin_s = st.selectbox("Spike-count bin width",[.05,.1,.25,.5,1.0],index=2,
                             format_func=lambda x:f"{x*1000:g} ms",key="corr_count_bin")
        if len(chosen)<2:
            st.info("Select at least two distinct neuronal units.")
            return
        st.divider()
        st.subheader("Pair timing")
        ref = st.selectbox("Reference unit",chosen,format_func=lambda u:f"Unit {u}",key="corr_ref")
        targets = [u for u in chosen if u!=ref]
        target = st.selectbox("Target unit",targets,format_func=lambda u:f"Unit {u}",key="corr_target")
        lag = st.select_slider("Maximum lag (ms)",options=[25,50,100,200],value=100,key="corr_lag")
        lag_bin = st.select_slider("Lag bin width (ms)",options=[1,2,5,10],value=5,key="corr_lag_bin")
        matrix_dl = st.empty()
        lag_dl = st.empty()
    with main, st.container(key="naw_results"):
        provenance(recording)
        st.subheader("Neural correlations")
        st.markdown("Compare synchronous spike-count fluctuations and relative spike timing in the selected observation scope.")
        binned = binned_spike_counts(recording,chosen,windows,bin_s)
        matrix,pairs = spike_count_correlations(binned)
        lag_table, lag_error = None, None
        try:
            lag_table = cross_correlogram(recording,ref,target,windows,lag,lag_bin)
        except ValueError as error:
            # A large full-phase pair analysis must not discard a valid
            # spike-count correlation matrix.
            lag_error = str(error)
        st.caption(f"{phase.capitalize()} · {len(chosen)} units · {len(binned.counts):,} complete bins "
                   f"· {binned.included_seconds:,.2f} s used for correlation "
                   f"· {max(0.,binned.observed_seconds-binned.included_seconds):,.3f} s of partial tails excluded")
        left,right = st.columns([1,1.15],gap="medium")
        with left:
            st.subheader("Spike-count correlation")
            matrix_png = show_figure(plot_correlation_matrix(matrix,chosen))
            st.caption("Pearson r on equal-duration count bins. Cells marked — are undefined (for example, constant spike counts).")
        with right:
            st.subheader(f"Cross-correlogram · Unit {ref} → {target}")
            if lag_table is None:
                st.info(f"Cross-correlogram unavailable: {lag_error}")
                cross_png = None
            else:
                cross_png = show_figure(plot_cross_correlogram(lag_table,ref,target))
                st.caption(f"{int(lag_table.pair_count.sum()):,} raw spike pairs · "
                           "positive lag means the target follows the reference. Pairs never cross observation gaps.")
        download_figure(matrix_png,"spike_count_correlation.png",matrix_dl)
        if cross_png is not None:
            download_figure(cross_png,"cross_correlogram.png",lag_dl)
        st.subheader("Pairwise correlation results")
        display = pairs.copy()
        display["abs_r"] = display.pearson_r.abs()
        display = display.sort_values("abs_r",ascending=False,na_position="last",kind="stable").drop(columns="abs_r")
        display = display.rename(columns={"unit_a":"Unit A","unit_b":"Unit B",
                                          "pearson_r":"Pearson r","complete_bins":"Complete bins"})
        show_table(display,identifiers=("Unit A","Unit B"),signed=("Pearson r",),
                   formats={"Pearson r":"{:+.3f}","Complete bins":"{:,.0f}"})
        st.caption("Descriptive associations only: no significance test, causal or synaptic connection inference, "
                   "rate normalization, or correction for common input, behavioral changes or recording-edge effects.")
        tables = {"binned_counts.csv":binned.to_frame(),"unit_map.csv":binned.unit_map(),
                  "pairwise_correlations.csv":pairs}
        figures = {"spike_count_correlation.png":matrix_png}
        if lag_table is not None:
            tables["cross_correlogram.csv"] = lag_table
            figures["cross_correlogram.png"] = cross_png
        export_bundle(recording,"neural_correlations",tables,
                      {"scope":scope,"phase":phase,"windows_s":windows,"unit_ids":chosen,
                       "count_bin_width_s":bin_s,"complete_bins":len(binned.counts),
                       "included_seconds":binned.included_seconds,"observed_seconds":binned.observed_seconds,
                       "partial_tail_policy":"discard incomplete count bins separately per interval",
                       "reference_unit":ref,"target_unit":target,"lag_ms":lag,"lag_bin_ms":lag_bin,
                       "lag_convention":"target timestamp minus reference timestamp",
                       "lag_counts":"raw pairs within common contiguous observation intervals",
                       "cross_correlogram_status":"computed" if lag_error is None else lag_error},
                      figures)


with st.container(key="naw_masthead"):
    brand, nav, source = st.columns([2.25, 4.0, 1.3], gap="small", vertical_alignment="center")
    with brand:
        st.markdown(
            '<div class="naw-brand"><span class="naw-mark" aria-hidden="true">'
            '<svg viewBox="0 0 90 42" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M1 22 H19 Q24 22 28 7 L36 35 Q39 42 45 4 L53 32 Q56 37 61 19 Q64 14 69 20 H89" '
            'stroke="#B84D47" stroke-width="3.1" stroke-linecap="round" stroke-linejoin="round"/></svg></span>'
            '<span class="naw-brand-name">NEURAL ACTIVITY WORKBENCH</span></div>',
            unsafe_allow_html=True,
        )
    with nav:
        page=st.segmented_control("Workspace",["Dataset","Spike trains","Firing rates","Head direction","Unit explorer","Correlations"],
                                  default="Spike trains",required=True,label_visibility="collapsed",
                                  width="stretch",key="workspace")
    with source:
        options = ["Synthetic demonstration"]
        if DATA.is_file():
            options.append("Local NWB recording")
        selected_source = st.selectbox("Recording source", options,
                                       key="recording_source",label_visibility="collapsed")

try:
    if selected_source=="Local NWB recording":
        sig=DATA.stat()
        with st.spinner("Opening local NWB recording..."):
            recording=load_local(str(DATA),sig.st_mtime_ns,sig.st_size)
    else:
        recording=load_demo()
    pages={"Dataset":dataset_page,"Spike trains":raster_page,"Firing rates":rates_page,
           "Head direction":direction_page,"Unit explorer":unit_page,"Correlations":correlation_page}
    with st.container(key="naw_workspace"):
        pages[page](recording)
except (ValueError, KeyError, OSError, ImportError) as error:
    st.error(f"Cannot complete the selected analysis: {error}")
st.divider()
st.caption(f"Neural Activity Workbench v{VERSION} · Exploratory software, not a medical device or clinical decision tool.")

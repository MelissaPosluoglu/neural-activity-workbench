"""Render one aligned firing-rate comparison (semantic HTML, no JS required).

The same source values drive the shared chart scale, table, and PNG export.
No rounding, clinical classification or calculation is applied to source data.
"""
from html import escape
import math

CORAL = "#B84D47"
GRAPHITE = "#4B5052"


def phase_palette(a, b):
    """Match wake/sleep across the app; provide two distinct colors for other labels."""
    known = {"wake": "coral", "sleep": "graphite"}
    first = known.get(str(a).lower(), "graphite" if str(b).lower() == "wake" else "coral")
    second = known.get(str(b).lower(), "graphite" if first == "coral" else "coral")
    if first == second:
        second = "graphite" if first == "coral" else "coral"
    return first, second


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def rate_scale(results):
    """Five equal intervals, extended to a readable power-of-ten based step."""
    numbers = (_number(x) for col in ("rate_a_hz", "rate_b_hz") for x in results[col])
    maximum = max((x for x in numbers if x is not None and x >= 0), default=0.0)
    target = maximum / 5 if maximum > 0 else .2
    if target <= 0 or not math.isfinite(target):
        target = .2
    magnitude = 10 ** math.floor(math.log10(target))
    step = next((x*magnitude for x in (1, 2, 2.5, 5, 10) if x*magnitude >= target), 10*magnitude)
    return tuple(step*i for i in range(6))


def _fmt(value, spec):
    n = _number(value)
    return "—" if n is None else format(n, spec)


def _position(value, end):
    number = _number(value)
    return None if number is None or number < 0 else min(100.0, max(0.0, number/end*100))


def _dots(a, b, end, color_a, color_b):
    x, y = _position(a, end), _position(b, end)
    items = ['<div class="naw-dumbbell" aria-hidden="true">']
    if x is not None and y is not None:
        items.append(f'<i class="naw-connector" style="left:{min(x,y):.6f}%;width:{abs(x-y):.6f}%"></i>')
    for point, color in ((x, color_a), (y, color_b)):
        if point is not None:
            items.append(f'<i class="naw-dot naw-dot-{color}" style="left:{point:.6f}%"></i>')
    items.append('</div>')
    return ''.join(items)


def comparison_html(results, phase_a, phase_b):
    """Escape every data label; table remains readable without colors."""
    a, b = escape(str(phase_a).capitalize()), escape(str(phase_b).capitalize())
    ticks = rate_scale(results)
    color_a, color_b = phase_palette(phase_a, phase_b)
    differences = [_number(x) for x in results["difference_hz"]]
    max_diff = max((abs(x) for x in differences if x is not None), default=0)
    axis = ''.join(f'<span style="left:{i*20}%">{tick:.4g}</span>' for i, tick in enumerate(ticks))
    html = [
        f'<div class="naw-rate-heading"><strong>{a} versus {b}</strong><span>Mean firing rate (Hz)</span></div>',
        f'<div class="naw-legend" style="margin:.6rem 0" aria-label="Comparison legend">'
        f'<span><i class="naw-key-{color_a}"></i>{a}</span><span><i class="naw-key-{color_b}"></i>{b}</span></div>',
        '<div class="naw-table-viewport" tabindex="0" role="region" aria-label="Firing rate comparison table; scroll horizontally for all columns">',
        '<table class="naw-rate-table"><thead><tr>',
        '<th scope="col">Unit</th>',
        f'<th class="naw-plot-head" scope="col">Rate comparison <span>(Hz)</span><div class="naw-axis-labels">{axis}</div></th>',
        f'<th scope="col">{a} (Hz)</th><th scope="col">{b} (Hz)</th>',
        f'<th scope="col">Δ Hz<small>{a} − {b}</small></th>',
        f'<th scope="col">{a} spikes</th><th scope="col">{b} spikes</th><th scope="col" class="naw-location">Location</th>',
        '</tr></thead><tbody>'
    ]
    for row in results.itertuples(index=False):
        delta = _number(row.difference_hz)
        fraction = abs(delta)/max_diff*100 if delta is not None and max_diff > 0 else 0
        negative = " naw-diff-negative" if delta is not None and delta < 0 else ""
        loc = escape(str(row.location), quote=True)
        unit = escape(str(row.unit_id), quote=True)
        html.append(
            f'<tr><th scope="row">{unit}</th><td class="naw-plot-cell">{_dots(row.rate_a_hz,row.rate_b_hz,ticks[-1],color_a,color_b)}</td>'
            f'<td>{_fmt(row.rate_a_hz,".3f")}</td><td>{_fmt(row.rate_b_hz,".3f")}</td>'
            f'<td><div class="naw-diff"><span class="naw-diff-track" aria-hidden="true"><i class="naw-diff-bar{negative}" style="width:{fraction:.4f}%"></i></span>'
            f'<span class="naw-diff-value">{_fmt(delta,"+.3f")}</span></div></td>'
            f'<td>{_fmt(row.count_a,",.0f")}</td><td>{_fmt(row.count_b,",.0f")}</td>'
            f'<td class="naw-location" title="{loc}">{loc}</td></tr>'
        )
    html.append('</tbody></table></div>')
    return ''.join(html)

"""Presentation-only styling for the interactive scientific data grids.

Raw numbers and their types are preserved: formatting and shading do not
alter the underlying analysis, sort order, CSV or research-bundle data.
"""
import math
import pandas as pd

INK = "#292B2D"
STRIPE = ("#FAFAF9", "#EEF0F0")
LABEL = ("#E2E4E5", "#DDE0E1")
ROSE = "#F9E5E2"
SILVER = "#D9DDDE"
MISSING = "#5B6265"


def _css(background, color=INK, bold=False):
    return f"background-color: {background}; color: {color}; font-weight: {'bold' if bold else 'normal'};"


def _finite(value):
    try:
        return math.isfinite(float(value)) and not pd.isna(value)
    except (ValueError, TypeError):
        return False


def cell_styles(frame, identifiers=(), emphasis=(), phase_columns=(), signed=()):
    """Build cell colors by position, keeping original row/index labels.

    Sign encodes A minus B, never clinical normality or severity. Phase
    coloring uses the same coral/graphite scheme as the recording timeline.
    """
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    for i in range(len(frame)):
        stripe = STRIPE[i % 2]
        for j, name in enumerate(frame.columns):
            value = frame.iat[i, j]
            fill = stripe
            bold = False
            color = INK
            if name in identifiers:
                fill, bold = LABEL[i % 2], True
            if name in emphasis:
                fill, bold = ROSE, True
            if name in phase_columns:
                phase = str(value).strip().lower()
                if phase == "wake":
                    fill, bold = ROSE, True
                elif phase == "sleep":
                    fill, bold = SILVER, True
            if name in signed:
                bold = True
                if _finite(value):
                    if float(value) > 0:
                        fill = ROSE
                    elif float(value) < 0:
                        fill = SILVER
            if pd.isna(value):
                fill, color, bold = stripe, MISSING, False
            styles.iat[i, j] = _css(fill, color, bold)
    return styles


def styled_table(frame, *, identifiers=(), emphasis=(), phase_columns=(), signed=(), formats=None):
    """Return a pandas Styler with Streamlit-supported colors and weights."""
    return frame.style.apply(
        cell_styles, axis=None, identifiers=identifiers, emphasis=emphasis,
        phase_columns=phase_columns, signed=signed,
    ).format(formats or {}, na_rep="—")

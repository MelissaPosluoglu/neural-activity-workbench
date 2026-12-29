"""Regression tests for the presentation-only styling of scientific tables."""
import importlib.util
import unittest
import pandas as pd
from pandas.testing import assert_frame_equal
from neuroscope.workbench_tables import cell_styles, styled_table, STRIPE, ROSE, SILVER, MISSING


class TableStylesTests(unittest.TestCase):
    def test_stripes_phase_colors_and_signed_values(self):
        frame = pd.DataFrame({
            "Unit": [1, 2, 3, 4],
            "Phase": ["wake", "sleep", "artifact", "wake"],
            "Rate (Hz)": [1.234567, 2.0, 0.1, float("nan")],
            "Difference": [1.5, -2.0, 0.0, float("nan")],
        }, index=[7, 4, 3, 9])
        original = frame.copy(deep=True)
        css = cell_styles(frame, identifiers=("Unit",), phase_columns=("Phase",),
                          signed=("Difference",))
        self.assertIn(STRIPE[0], css.loc[7, "Rate (Hz)"])
        self.assertIn(STRIPE[1], css.loc[4, "Rate (Hz)"])
        self.assertIn(ROSE, css.loc[7, "Phase"])
        self.assertIn(SILVER, css.loc[4, "Phase"])
        self.assertIn(ROSE, css.loc[7, "Difference"])
        self.assertIn(SILVER, css.loc[4, "Difference"])
        self.assertIn(STRIPE[0], css.loc[3, "Difference"])
        self.assertIn(MISSING, css.loc[9, "Difference"])
        self.assertIn("font-weight: bold", css.loc[7, "Unit"])
        assert_frame_equal(original, frame)

    def test_emphasis_does_not_change_raw_measurements(self):
        frame = pd.DataFrame({"Preferred angle (°)": [359.9999, None], "Resultant length": [0.27, 0.0]})
        original = frame.copy(deep=True)
        css = cell_styles(frame, emphasis=("Preferred angle (°)", "Resultant length"))
        self.assertIn(ROSE, css.iloc[0, 0])
        self.assertIn(MISSING, css.iloc[1, 0])
        self.assertEqual(frame.iloc[0, 0], 359.9999)
        assert_frame_equal(original, frame)

    @unittest.skipUnless(importlib.util.find_spec("jinja2"), "pandas Styler requires Jinja2")
    def test_styler_renders_with_numeric_types_and_missing_values(self):
        frame = pd.DataFrame({"Unit": [1, 2], "Rate (Hz)": [1.234567, None]})
        style = styled_table(frame, identifiers=("Unit",), formats={"Rate (Hz)": "{:.3f}"})
        html = style.to_html()
        self.assertIn("1.235", html)
        self.assertIn("—", html)
        self.assertIn("background-color:", html)
        assert_frame_equal(frame, style.data)


if __name__ == "__main__":
    unittest.main()

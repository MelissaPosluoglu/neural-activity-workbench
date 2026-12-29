"""Regression tests for the aligned plotting/table presentation."""
import re
import unittest
import pandas as pd
from pandas.testing import assert_frame_equal
from neuroscope.workbench import synthetic_recording, firing_rates
from neuroscope.workbench_comparison import comparison_html, phase_palette, rate_scale


class ComparisonPresentationTests(unittest.TestCase):
    def test_comparison_uses_one_row_per_unit_and_uses_actual_values(self):
        rec = synthetic_recording()
        results = firing_rates(rec, [3, 1, 2]).sort_values("rate_a_hz", ascending=False)
        unchanged = results.copy(deep=True)
        html = comparison_html(results, "wake", "sleep")
        self.assertEqual(len(re.findall(r'<th scope="row">', html)), len(results))
        self.assertEqual(html.count('class="naw-connector"'), len(results))
        for row in results.itertuples(index=False):
            self.assertIn(f'<th scope="row">{row.unit_id}</th>', html)
            self.assertIn(f"{row.rate_a_hz:.3f}", html)
            self.assertIn(f"{row.rate_b_hz:.3f}", html)
            self.assertIn(f"{row.difference_hz:+.3f}", html)
        self.assertEqual(re.findall(r'<th scope="row">(\d+)</th>', html),
                         [str(u) for u in results.unit_id])
        self.assertGreaterEqual(rate_scale(results)[-1],
                                max(results.rate_a_hz.max(), results.rate_b_hz.max()))
        assert_frame_equal(results, unchanged)

    def test_phase_colors_stay_consistent_when_reversed(self):
        self.assertEqual(phase_palette("wake", "sleep"), ("coral", "graphite"))
        self.assertEqual(phase_palette("sleep", "wake"), ("graphite", "coral"))
        self.assertEqual(len(set(phase_palette("artifact", "wake"))), 2)

    def test_missing_values_negative_difference_and_escaping(self):
        frame = pd.DataFrame([{"unit_id":"<script>", "location":'"<img src=x onerror=alert(1)>',
                               "rate_a_hz":0., "rate_b_hz":1.5, "difference_hz":-1.5,
                               "count_a":0, "count_b":15},
                              {"unit_id":2, "location":"unknown", "rate_a_hz":None,
                               "rate_b_hz":0., "difference_hz":None, "count_a":None, "count_b":0}])
        html = comparison_html(frame, "wake", "<script>")
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("naw-diff-negative", html)
        self.assertIn("-1.500", html)
        self.assertIn("—", html)
        self.assertNotIn("nan%", html.lower())
        for percent in re.findall(r'(?:left|width):([0-9.]+)%', html):
            self.assertTrue(0 <= float(percent) <= 100)
        self.assertGreater(rate_scale(pd.DataFrame({"rate_a_hz":[0.],"rate_b_hz":[0.]}))[-1], 0)


if __name__ == "__main__":
    unittest.main()

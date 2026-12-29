"""Headless Streamlit smoke test; requires Streamlit installed."""
from pathlib import Path
import unittest
try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "Streamlit AppTest not installed")
class AppSmokeTests(unittest.TestCase):
    def test_demo_pages(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60)
        app.run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.error),0)
        self.assertEqual(app.segmented_control(key="workspace").value,"Spike trains")
        self.assertTrue(any("Simulation mode" in item.value for item in app.markdown))
        for page in ("Dataset","Firing rates","Head direction","Unit explorer","Correlations","Spike trains"):
            with self.subTest(page=page):
                app.segmented_control(key="workspace").set_value(page).run()
                self.assertEqual(len(app.exception),0)
                self.assertEqual(len(app.error),0)
                self.assertGreater(len(app.title),0)

    def test_correlation_scope_and_minimum_selection(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60)
        app.run()
        app.segmented_control(key="workspace").set_value("Correlations").run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.error),0)
        app.radio(key="corr_scope").set_value("Entire behavioral phase").run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.error),0)
        selected=app.multiselect(key="corr_units").value
        app.multiselect(key="corr_units").set_value(selected[:1]).run()
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any("at least two distinct" in item.value.lower() for item in app.info))

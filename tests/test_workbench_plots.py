"""Ensure every new figure renders against real generated analysis arrays."""
import unittest
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from neuroscope.workbench import (
    synthetic_recording, raster, population_activity, firing_rates,
    head_direction_tuning, isi_ms, autocorrelogram,
)
from neuroscope.workbench_plots import (
    plot_timeline, plot_raster_and_activity, plot_rates,
    plot_direction, plot_occupancy, plot_unit,
)


class PlotTests(unittest.TestCase):
    def test_all_figures_render(self):
        rec=synthetic_recording()
        spikes=raster(rec,[1,2,3],0,30)
        activity=population_activity(spikes,30)
        tuning,_=head_direction_tuning(rec,[1,2],36)
        isi=isi_ms(rec.spikes[1],[[0,30]])
        acg=autocorrelogram(rec.spikes[1],[[0,30]])
        figs=[plot_timeline(rec,(0,30)),plot_raster_and_activity(spikes,30,activity),
              plot_rates(firing_rates(rec,[1,2,3])),plot_direction(tuning,[1,2]),
              plot_occupancy(tuning),plot_unit(isi,acg)]
        for fig in figs:
            with self.subTest(figure=fig):
                try:
                    out=BytesIO()
                    fig.savefig(out,format="png",dpi=90)
                    self.assertTrue(out.getvalue().startswith(b"\x89PNG"))
                    self.assertGreater(len(out.getvalue()),1000)
                finally:
                    plt.close(fig)
        self.assertEqual(plt.get_fignums(),[])


if __name__=="__main__":
    unittest.main()

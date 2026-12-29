"""Independent numerical checks for the neuronal correlation workspace."""
import unittest
from io import BytesIO
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from neuroscope.workbench import Recording, synthetic_recording
from neuroscope.workbench_correlations import (
    binned_spike_counts, spike_count_correlations, cross_correlogram,
)
from neuroscope.workbench_correlation_plots import plot_correlation_matrix, plot_cross_correlogram


def fixture(spikes, support):
    return Recording("Fixture","Synthetic fixture",np.array(support,dtype=float),
                     [("wake",float(a),float(b)) for a,b in support],
                     {u: np.array(t,dtype=float) for u,t in spikes.items()}, {},
                     np.array([],dtype=float),np.array([],dtype=float),np.empty((0,2)))


def series_spikes(counts):
    return [i+(j+1)/(n+1) for i,n in enumerate(counts) for j in range(n)]


class CorrelationTests(unittest.TestCase):
    def test_complete_bins_exclude_gaps_and_tails(self):
        rec = fixture({1:[0,.49,.5,1.0,1.1,1.9,2,2.5,2.99,3,3.1],
                       2:[.1,.6,2.1,3.0]},[[0,1.1],[2,3.1]])
        b = binned_spike_counts(rec,[1,2],[[0,3.1]],.5)
        np.testing.assert_allclose(b.starts,[0,.5,2,2.5])
        np.testing.assert_allclose(b.ends,[.5,1,2.5,3])
        np.testing.assert_array_equal(b.counts,[[2,1],[1,1],[1,1],[2,0]])
        self.assertAlmostEqual(b.observed_seconds,2.2)
        self.assertAlmostEqual(b.included_seconds,2.0)
        self.assertEqual(list(b.to_frame().columns),["start_s","end_s","unit_1_count","unit_2_count"])
        self.assertEqual(b.unit_map().unit_id.tolist(),[1,2])

    def test_pearson_perfect_positive_negative_and_constant(self):
        rec=fixture({1:series_spikes([0,1,2,3]),
                     2:series_spikes([0,1,2,3]),
                     3:series_spikes([3,2,1,0]),
                     4:series_spikes([1,1,1,1])},[[0,4]])
        matrix,pairs=spike_count_correlations(binned_spike_counts(rec,[1,2,3,4],rec.support,1))
        np.testing.assert_allclose(matrix[:3,:3],[[1,1,-1],[1,1,-1],[-1,-1,1]],atol=1e-12)
        self.assertTrue(np.isnan(matrix[3,:]).all())
        self.assertTrue(np.isnan(matrix[:,3]).all())
        self.assertEqual(len(pairs),6)
        self.assertEqual(int(pairs.pearson_r.notna().sum()),3)

    def test_cross_lag_direction_and_coincident_spikes(self):
        rec=fixture({1:[.1,.5],2:[.1,.11,.48]},[[0,1]])
        table=cross_correlogram(rec,1,2,rec.support,25,5)
        observed=dict(zip(table.lag_ms,table.pair_count))
        self.assertEqual(observed[0],1)
        self.assertEqual(observed[10],1)
        self.assertEqual(observed[-20],1)
        self.assertEqual(int(table.pair_count.sum()),3)
        reverse=cross_correlogram(rec,2,1,rec.support,25,5)
        np.testing.assert_array_equal(table.pair_count.to_numpy(),reverse.pair_count.to_numpy()[::-1])

    def test_cross_pairs_never_bridge_observation_gap(self):
        rec=fixture({1:[.999],2:[1.011]},[[0,1],[1.01,2]])
        table=cross_correlogram(rec,1,2,[[0,2]],25,5)
        self.assertEqual(int(table.pair_count.sum()),0)

    def test_cross_counts_agree_with_independent_pair_reference(self):
        rec=fixture({1:[.01,.03,.07,.095,.105,.2],2:[.01,.025,.05,.099,.111,.2]},
                    [[0,.1],[.105,.25]])
        lag,step=25,5
        actual=cross_correlogram(rec,1,2,rec.support,lag,step)
        expected={float(center):0 for center in actual.lag_ms}
        for lo,hi in rec.support:
            for a in rec.spikes[1]:
                for b in rec.spikes[2]:
                    if lo<=a<hi and lo<=b<hi:
                        delta=(b-a)*1000
                        if abs(delta)<=lag+1e-9:
                            center=np.sign(delta)*int(np.floor(abs(delta)/step+.5+1e-10))*step
                            expected[float(center)]+=1
        self.assertEqual(dict(zip(actual.lag_ms,actual.pair_count)),expected)

    def test_rejects_bad_selection_and_unbounded_work(self):
        rec=fixture({1:[.1],2:[.2]},[[0,100]])
        for ids,bin_s in [([1],.25),([1,1],.25),([1,3],.25),([1,2],0),([1,2],.000001),([1,2],100)]:
            with self.subTest(ids=ids,bin_s=bin_s):
                with self.assertRaises(ValueError):
                    binned_spike_counts(rec,ids,rec.support,bin_s)
        for ref,target,lag,width in [(1,1,100,5),(1,3,100,5),(1,2,0,5),(1,2,100,.001)]:
            with self.subTest(ref=ref,target=target,lag=lag,width=width):
                with self.assertRaises(ValueError):
                    cross_correlogram(rec,ref,target,rec.support,lag,width)
        dense=fixture({1:[.5]*1600,2:[.5]*1600},[[0,1]])
        with self.assertRaisesRegex(ValueError,"Too many close spike pairs"):
            cross_correlogram(dense,1,2,dense.support,100,5)

    def test_figures_render_and_simulation_is_finite(self):
        rec=synthetic_recording()
        bin_data=binned_spike_counts(rec,[1,2,3],rec.phase("wake"),.25)
        mat,pairs=spike_count_correlations(bin_data)
        self.assertTrue(np.isfinite(mat).all())
        self.assertTrue(np.all(np.abs(mat)<=1))
        lag=cross_correlogram(rec,1,2,[[0,30]],100,5)
        for fig in (plot_correlation_matrix(mat,bin_data.unit_ids),plot_cross_correlogram(lag,1,2)):
            try:
                buf=BytesIO()
                fig.savefig(buf,format="png",dpi=90)
                self.assertTrue(buf.getvalue().startswith(b"\x89PNG"))
                self.assertGreater(len(buf.getvalue()),1000)
            finally:
                plt.close(fig)


if __name__=="__main__":
    unittest.main()

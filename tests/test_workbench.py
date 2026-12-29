"""Numerical regression tests (unittest and pytest compatible)."""
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from neuroscope.workbench import (
    Recording, intervals, intersect, exposure, raster, population_activity,
    firing_rates, isi_ms, unit_summary, autocorrelogram, head_direction_tuning,
    synthetic_recording, normalize_epoch_tags, from_nwb,
)


def sample():
    return Recording(
        "Fixture", "Synthetic test data", np.array([[0,4],[5,7]]),
        [("wake",0,4),("sleep",5,7)],
        {1:np.array([.2,.7,1.2,3.8,4,5.1,5.4,6.1,7.]),
         2:np.array([.1,3.9])},
        {1:"adn",2:"other"}, np.arange(5,dtype=float),
        np.pi*np.array([.25,.75,1.25,1.75,.25]),np.array([[0,4]]),
    )


class WorkbenchTests(unittest.TestCase):
    def test_interval_union_and_gap(self):
        np.testing.assert_array_equal(intervals([[0,2],[1,3],[5,6]]),[[0,3],[5,6]])
        np.testing.assert_array_equal(intersect([[0,5]],[[1,2],[4,6]]),[[1,2],[4,5]])
        self.assertEqual(exposure([[0,2],[1,4],[5,7]]),6)
        with self.assertRaises(ValueError):
            intervals([[2,1]])

    def test_recording_window_and_half_open_end(self):
        data=raster(sample(),[1],0,4)
        np.testing.assert_allclose(data[1],[.2,.7,1.2,3.8])
        with self.assertRaises(ValueError):
            raster(sample(),[1],3,3)

    def test_population_counts_partial_final_bin(self):
        data={1:np.array([0,.1,.25,.5,.74,.75]),2:np.array([.1,.7])}
        result=population_activity(data,.75,.3)
        self.assertEqual(result.spike_count.sum(),7)
        np.testing.assert_array_equal(result.spike_count,[4,1,2])
        np.testing.assert_allclose(result.end_s,[.3,.6,.75])
        self.assertAlmostEqual(result.population_rate_hz.iloc[-1],2/.15)
        with self.assertRaises(ValueError):
            population_activity(data,1,.0000001)

    def test_firing_rates_use_only_observed_time(self):
        result=firing_rates(sample(),[1,2])
        row=result.iloc[0]
        self.assertEqual(row.count_a,4)
        self.assertEqual(row.count_b,3)
        self.assertAlmostEqual(row.rate_a_hz,1)
        self.assertAlmostEqual(row.rate_b_hz,1.5)
        self.assertAlmostEqual(row.difference_hz,-.5)
        self.assertEqual(result.rate_b_hz.iloc[1],0)

    def test_isi_excludes_observation_gaps(self):
        t=np.array([.1,.3,5.2,5.6])
        win=[[0,1],[5,6]]
        np.testing.assert_allclose(isi_ms(t,win),[200,400])
        stats=unit_summary(t,win)
        self.assertEqual(stats["spike_count"],4)
        self.assertEqual(stats["mean_rate_hz"],2)
        self.assertAlmostEqual(stats["median_isi_ms"],300)
        self.assertAlmostEqual(stats["isi_cv"],1/3)
        self.assertIsNone(unit_summary([.5],[[0,1]])["median_isi_ms"])

    def test_autocorrelation_pair_counts_and_symmetry(self):
        t=np.array([.01,.02,.03,.5])
        result=autocorrelogram(t,[[0,1]],max_lag_ms=30,bin_ms=10)
        values=dict(zip(result.lag_ms,result.pair_count))
        self.assertEqual(values[0],0)
        self.assertEqual(values[10],2)
        self.assertEqual(values[-10],2)
        self.assertEqual(values[20],1)
        self.assertEqual(values[-20],1)
        self.assertEqual(sum(values.values()),6)
        # Across gaps, never count pairs, even if the lag is short.
        result=autocorrelogram([.099,.101],[[0,.100],[.101,.2]],10,1)
        self.assertEqual(result.pair_count.sum(),0)

    def test_coincident_spikes_are_distinct_pairs(self):
        result=autocorrelogram([.1,.1],[[0,1]],10,2)
        self.assertEqual(result.loc[result.lag_ms==0,"pair_count"].iloc[0],2)

    def test_angular_occupancy_and_rates(self):
        table,summary=head_direction_tuning(sample(),[1],bins=4)
        np.testing.assert_allclose(table.occupancy_s,[1,1,1,1])
        np.testing.assert_allclose(table.unit_1_hz,[2,1,0,1])
        self.assertAlmostEqual(summary.tracked_seconds.iloc[0],4)
        self.assertGreater(summary.mean_resultant_length.iloc[0],0)

    def test_missing_angle_and_tracking_gap(self):
        rec=sample()
        rec.head_times=np.array([0.,1.,2.,9.,10.])
        rec.head_angles=np.array([.2,np.nan,.3,.1,.1])
        rec.head_support=np.array([[0.,10.]])
        table,summary=head_direction_tuning(rec,[1],bins=4)
        np.testing.assert_allclose(table.occupancy_s,[1,0,0,0])
        self.assertTrue(table.unit_1_hz.iloc[1:].isna().all())
        self.assertTrue(np.isnan(summary.mean_resultant_length.iloc[0])
                        if summary.mean_resultant_length.iloc[0] is not None else True)

    def test_normalize_nwb_epoch_tags(self):
        self.assertEqual(normalize_epoch_tags(["wake"]), ("wake",))
        self.assertEqual(normalize_epoch_tags(np.array(["sleep"])), ("sleep",))
        self.assertEqual(normalize_epoch_tags("['sleep']"), ("sleep",))
        self.assertEqual(normalize_epoch_tags(b" Wake "), ("wake",))
        self.assertEqual(normalize_epoch_tags(["wake", "artifact", "wake"]), ("wake", "artifact"))
        self.assertEqual(normalize_epoch_tags([]), ())
        with self.assertRaises(ValueError):
            normalize_epoch_tags("[not_a_literal]")
        with self.assertRaises(ValueError):
            normalize_epoch_tags(42)

    def test_adapter_expands_real_nwb_tag_shapes(self):
        support = SimpleNamespace(start=np.array([0.]), end=np.array([8.]))
        class Units(dict):
            time_support = support
            def getby_category(self, name):
                return {"adn": self}
        units = Units({1: SimpleNamespace(index=np.array([.5, 2.5, 4.5, 6.5]))})
        epochs = SimpleNamespace(
            start=np.array([0., 2., 4., 6.]), end=np.array([2., 4., 6., 8.]),
            tags=[np.array(["wake"]), ["sleep"], "['wake']", ["sleep", "artifact"]],
        )
        hd = SimpleNamespace(index=np.arange(9.), values=np.zeros(9), time_support=support)
        dataset = {"units": units, "epochs": epochs, "ry": hd}
        fake_loader = SimpleNamespace(open_dataset=lambda _: nullcontext(dataset))
        with patch.dict(sys.modules, {"neuroscope.data_loader": fake_loader}):
            rec = from_nwb(Path("example.nwb"))
        self.assertEqual(rec.phases, ["artifact", "sleep", "wake"])
        np.testing.assert_array_equal(rec.phase("wake"), [[0, 2], [4, 6]])
        np.testing.assert_array_equal(rec.phase("sleep"), [[2, 4], [6, 8]])
        np.testing.assert_array_equal(rec.phase("artifact"), [[6, 8]])
        rates = firing_rates(rec, [1])
        self.assertEqual(rates.count_a.iloc[0], 2)
        self.assertEqual(rates.count_b.iloc[0], 2)
        self.assertEqual(rec.locations, {1: "adn"})

    def test_synthetic_is_deterministic_and_analyzable(self):
        a,b=synthetic_recording(),synthetic_recording()
        self.assertEqual(len(a.spikes),18)
        self.assertIn("Simulated",a.source)
        for key in a.spikes:
            np.testing.assert_array_equal(a.spikes[key],b.spikes[key])
        self.assertAlmostEqual(exposure(a.support),600)
        self.assertEqual(len(firing_rates(a,list(a.spikes))),18)
        table,_=head_direction_tuning(a,[1,2],bins=36)
        self.assertAlmostEqual(table.occupancy_s.sum(),exposure(a.phase("wake")),places=4)
        data=raster(a,[1,2],10,30)
        self.assertEqual(population_activity(data,30).spike_count.sum(),sum(map(len,data.values())))


if __name__=="__main__":
    unittest.main()

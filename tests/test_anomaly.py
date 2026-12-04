import numpy as np
import pandas as pd
from conftest import make_series

from cta import anomaly as A


def test_robust_z_flags_spike_and_not_normal_points():
    s = make_series(spike_at=[1500])
    z = A.robust_z_scores(s)
    assert z[1500] > 5 and z[1500] > 3 * np.median(z[A.WARMUP :])
    assert np.median(z[A.WARMUP :]) < 2


def test_robust_z_flat_series_is_finite():
    s = pd.Series(np.ones(600), index=pd.date_range("2014-01-01", periods=600, freq="5min"))
    z = A.robust_z_scores(s)
    assert np.all(np.isfinite(z))


def test_stl_scores_highlight_spike():
    s = make_series(spike_at=[1200])
    sc = A.stl_scores(s)
    assert sc[1200:1203].max() > 8


def test_iforest_scores_rank_spike_high():
    s = make_series(spike_at=[1300])
    sc = A.iforest_scores(s)
    assert sc[1300:1303].max() >= np.quantile(sc, 0.99)


def test_flag_points_respects_warmup_and_rules():
    sc = np.zeros(1000)
    sc[10] = 100  # inside warmup
    sc[900] = 100
    flags = A.flag_points(sc, ("z", 5.0))
    assert not flags[10] and flags[900]
    q = A.flag_points(np.arange(1000, dtype=float), ("q", 0.99))
    assert q.sum() >= 1 and not q[: A.WARMUP].any()


def test_to_events_merges_small_gaps():
    idx = pd.date_range("2014-01-01", periods=100, freq="5min")
    flags = np.zeros(100, dtype=bool)
    flags[[10, 11, 14, 40]] = True
    ev = A.to_events(idx, flags, np.ones(100))
    assert len(ev) == 2
    assert ev[0].n_points == 3 and ev[0].start == idx[10] and ev[0].end == idx[14]


def test_to_events_empty():
    idx = pd.date_range("2014-01-01", periods=10, freq="5min")
    assert A.to_events(idx, np.zeros(10, dtype=bool), np.zeros(10)) == []


def test_evaluate_events_counts_tp_fp_and_delay():
    idx = pd.date_range("2014-01-01", periods=200, freq="5min")
    win = [(idx[50], idx[70])]
    flags = np.zeros(200, dtype=bool)
    flags[[55, 120]] = True
    ev = A.to_events(idx, flags, np.ones(200))
    r = A.evaluate_events(ev, idx[flags], win)
    assert (r.n_events, r.tp_events, r.fp_events) == (2, 1, 1)
    assert r.windows_detected == 1 and r.delays_min == [25.0]
    assert abs(r.window_fracs[0] - 0.25) < 1e-9


def test_evaluate_events_missed_window():
    idx = pd.date_range("2014-01-01", periods=100, freq="5min")
    r = A.evaluate_events([], idx[:0], [(idx[10], idx[20])])
    assert r.windows_detected == 0 and r.delays_min == []


def test_prf_values_and_undefined():
    m = A.prf(tp_events=1, n_events=4, detected=1, n_windows=2)
    assert m["precision"] == 0.25 and m["recall"] == 0.5
    assert abs(m["f1"] - 1 / 3) < 1e-9
    assert A.prf(0, 0, 0, 0) == {"precision": None, "recall": None, "f1": None}
    assert A.prf(0, 3, 0, 2)["f1"] == 0.0


def test_run_detector_end_to_end_detects_labeled_spike():
    s = make_series(spike_at=[1500])
    win = [(s.index[1400], s.index[1600])]
    for name in ("mad", "stl", "iforest"):
        events, _, _, ev = A.run_detector(name, s, win)
        assert ev.windows_detected == 1, name
        assert ev.delays_min, name


def test_random_baseline_is_deterministic_and_budgeted():
    s = make_series(spike_at=[1500])
    win = [(s.index[1400], s.index[1600])]
    a = A.random_baseline(s, win, n_flags=10, n_draws=5, seed=1)
    b = A.random_baseline(s, win, n_flags=10, n_draws=5, seed=1)
    assert [x.n_events for x in a] == [x.n_events for x in b]
    assert all(x.n_events <= 10 for x in a)


def test_sweep_more_strict_threshold_flags_fewer_events():
    s = make_series(spike_at=[1500])
    rows = A.sweep("mad", s, [])
    counts = [r["ev"].n_events for r in rows]
    assert counts == sorted(counts, reverse=True)

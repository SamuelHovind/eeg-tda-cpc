"""Stage 3 (pipeline v2): connectivity per window and band, halves, surrogate null, benchmarks."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from eegtda.cohort import metadata
from eegtda.config import Config
from eegtda.connectivity import stage as stage3
from eegtda.connectivity.dwpli import SubEpochDesign, dwpli_from_spectra, subepoch_spectra
from eegtda.connectivity.surrogate_null import (
    channel_shifts,
    fraction_above,
    min_gap_for,
    min_pair_distance,
    signflip_null,
    surrogate_null,
)
from eegtda.connectivity.window_benchmarks import amplitude_uv, band_power
from eegtda.paths import Paths
from eegtda.preprocessing.edf import EdfFile
from eegtda.preprocessing.harmonize import harmonize_patient
from eegtda.schemas import window_benchmark_columns
from eegtda.topology import stage as stage4
from eegtda.windows import stage as stage2

from .edf_writer import write_edf
from .test_stage1 import LABELS_OLD

FS = 128
IU = np.triu_indices(19, 1)
COUPLED = range(6)  # channels sharing a lagged alpha source


def _cfg(cfg_pilot: Config, **decisions) -> Config:
    return dataclasses.replace(cfg_pilot, decisions=cfg_pilot.decisions.override(**decisions))


def _pink(rng, c, n, fs):
    """1/f noise with unit SD per channel."""
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = 1.0
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal((c, n))) / np.sqrt(f), n=n)
    return x / x.std(axis=1, keepdims=True)


def _coupled(rng, n, fs, lag_samples, amp=6.0, noise=1.0):
    """Pink noise in 19 channels plus one alpha source fed with increasing lags into channels 0-5."""
    from scipy.signal import butter, sosfiltfilt

    x = noise * _pink(rng, 19, n, fs)
    src = (
        sosfiltfilt(
            butter(4, [8, 12], btype="band", fs=fs, output="sos"), rng.standard_normal(n + 40)
        )
        * amp
    )
    for c in COUPLED:
        x[c] += src[c * lag_samples : c * lag_samples + n]
    return x


# ---- pieces --------------------------------------------------------------------------------------
def test_choose_subepochs():
    clean = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=bool)
    assert stage3.choose_subepochs(clean, 4, "all_clean", np.random.default_rng(0)).tolist() == [
        0,
        1,
        3,
        4,
        5,
        7,
    ]
    a = stage3.choose_subepochs(clean, 4, "fixed_k", np.random.default_rng(1))
    b = stage3.choose_subepochs(clean, 4, "fixed_k", np.random.default_rng(1))
    assert (
        a.tolist() == b.tolist()
        and a.size == 4
        and set(a) <= {0, 1, 3, 4, 5, 7}
        and np.all(np.diff(a) > 0)
    )
    with pytest.raises(ValueError):
        stage3.choose_subepochs(clean, 7, "all_clean", np.random.default_rng(0))
    with pytest.raises(ValueError):
        stage3.choose_subepochs(clean, 4, "most", np.random.default_rng(0))


def test_surrogate_shifts_keep_overlapping_subepochs_apart():
    assert min_gap_for(0.5) == 2 and min_gap_for(0.0) == 1 and min_gap_for(0.75) == 4
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = channel_shifts(50, 19, rng)
        assert len(set(s.tolist())) == 19 and min_pair_distance(s, 50) >= 2
    assert min_pair_distance(channel_shifts(29, 19, rng), 29) == 1  # delta at K=29 cannot keep 2
    with pytest.raises(ValueError):
        channel_shifts(10, 19, rng)


@pytest.mark.parametrize("method", ["signflip", "shift"])
def test_surrogate_null_false_positive_rate_and_power(method):
    rng = np.random.default_rng(1)
    d = SubEpochDesign(2.0, 0.5)
    n = 60 * FS
    fr = []
    for _ in range(15):
        spec = subepoch_spectra(_pink(rng, 19, n, FS), FS, (4.0, 13.0), d)
        res = surrogate_null(spec, 10, rng, 0.5, method)
        assert res["gap_ok"] and res["null"].shape == (10, 171)
        fr.append(fraction_above(dwpli_from_spectra(spec)[IU], res["q95"]))
    assert 0.02 < np.mean(fr) < 0.09  # about the nominal 5 %
    spec = subepoch_spectra(_coupled(rng, n, FS, 3), FS, (4.0, 13.0), d)
    w = dwpli_from_spectra(spec)
    res = surrogate_null(spec, 10, rng, 0.5, method)
    coupled = np.array([w[i, j] for i in COUPLED for j in COUPLED if i < j])
    assert (coupled > res["q95"]).all()  # every planted pair is above the null
    assert fraction_above(w[IU], res["q95"]) > 15 / 171  # 9 % true pairs plus a few false positives
    spec4 = subepoch_spectra(_coupled(rng, n, FS, 3), FS, (1.0, 4.0), SubEpochDesign(4.0, 0.5))
    # shift cannot keep every pair 2 sub-epochs apart at K=29: flagged, not hidden
    assert surrogate_null(spec4, 5, rng, 0.5, method)["gap_ok"] == (method == "signflip")


def test_signflip_with_all_signs_kept_is_the_estimator():
    rng = np.random.default_rng(4)
    spec = subepoch_spectra(_pink(rng, 19, 60 * FS, FS), FS, (4.0, 13.0), SubEpochDesign(2.0, 0.5))

    class Plus:  # a "random" generator that never flips
        def choice(self, a, size):
            return np.ones(size)

        def integers(self, n):
            return 0

    for block in (1, 4):
        assert np.allclose(signflip_null(spec, 1, Plus(), block)[0], dwpli_from_spectra(spec)[IU])


def _zero_lag(rng, kind, n):
    """No lagged coupling: one shared source at zero lag (volume conduction) plus noise."""
    t = np.arange(n) / FS
    if kind == "stable rhythm":
        src = np.sin(2 * np.pi * 7.3 * t)
    else:  # periodic discharges, 0.9 / s
        src = sum(np.exp(-(((t - b) / 0.03) ** 2)) for b in np.arange(0.2, n / FS, 1.1))
        src = src / src.std()
    return 3 * rng.uniform(0.5, 1.5, (19, 1)) * src + rng.normal(0, 1, (19, n))


@pytest.mark.parametrize("kind", ["stable rhythm", "periodic discharges"])
def test_signflip_stays_calibrated_where_shift_leaks_coupling(kind):
    rng = np.random.default_rng(5)
    d = SubEpochDesign(2.0, 0.5)
    low = {"signflip": [], "shift": []}
    high = {"signflip": [], "shift": []}
    for _ in range(4):
        spec = subepoch_spectra(_zero_lag(rng, kind, 60 * FS), FS, (4.0, 13.0), d)
        z = dwpli_from_spectra(spec)[IU]
        for m in low:
            null = surrogate_null(spec, 10, rng, 0.5, m)["null"]
            low[m].append(np.mean(z < np.quantile(null, 0.05)))
            high[m].append(np.mean(z > np.quantile(null, 0.95)))
    assert 0.02 < np.mean(low["signflip"]) < 0.09 and 0.02 < np.mean(high["signflip"]) < 0.09
    assert np.mean(low["shift"]) > 0.3  # the shifted surrogates contain coupling the data lack
    with pytest.raises(ValueError, match="surrogate_method"):
        surrogate_null(spec, 2, rng, 0.5, "phase")


def test_benchmarks_have_physical_units():
    rng = np.random.default_rng(2)
    d = SubEpochDesign(2.0, 0.5)
    noise = rng.normal(0, 10, (19, 60 * FS))
    assert amplitude_uv(noise, FS, d, np.arange(59)) == pytest.approx(10, rel=0.05)
    t = np.arange(60 * FS) / FS
    sine = np.tile(20 * np.sin(2 * np.pi * 10 * t), (19, 1))
    absolute, rel = band_power(sine, FS, d, np.arange(59), (4.0, 13.0))
    assert absolute == pytest.approx(200, rel=0.01) and rel == pytest.approx(1.0, abs=0.01)
    assert band_power(sine, FS, d, np.arange(59), (1.0, 4.0))[1] < 0.01


def test_subepoch_spectra_index_checks():
    d = SubEpochDesign(2.0, 0.5)
    x = np.random.default_rng(0).standard_normal((19, 60 * FS))
    assert subepoch_spectra(x, FS, (4.0, 13.0), d, np.array([0, 5, 58])).shape[0] == 3
    with pytest.raises(IndexError):
        subepoch_spectra(x, FS, (4.0, 13.0), d, np.array([59]))
    with pytest.raises(ValueError):
        dwpli_from_spectra(subepoch_spectra(x, FS, (4.0, 13.0), d, np.array([3])))


# ---- end to end ----------------------------------------------------------------------------------
def _dataset(tmp_path, cfg, seconds=360, artifact=(130.0, 140.0), seed=3):
    """One patient, one 256 Hz file: coupled alpha in channels 0-5, a 900 uV artifact."""
    rng = np.random.default_rng(seed)
    root = tmp_path / "ds"
    root.mkdir()
    n = int(256 * seconds)
    x = _coupled(rng, n, 256, 6, amp=60.0, noise=20.0)  # about 20 uV background, continuous
    if artifact:  # 900 uV at 5 Hz on three electrodes: survives the band-pass (unlike a DC step)
        # and the average reference (unlike an artifact common to all channels)
        a, b = int(artifact[0] * 256), int(artifact[1] * 256)
        x[7:10, a:b] += 900.0 * np.sin(2 * np.pi * 5 * np.arange(b - a) / 256)
    sig = [(lab, 256.0, x[i]) for i, lab in enumerate(LABELS_OLD)] + [
        ("EKG", 256.0, rng.normal(size=n))
    ]
    write_edf(root / "R0.edf", sig)
    ed = EdfFile(root / "R0.edf")
    (root / "R0.json").write_text(json.dumps({"channels": [
        {"label": s.label, "physical_dimension": "uV", "sample_count": ed.n_samples(s.label),
         "sampling_rate_hz": 256.0} for s in ed.signals]}))  # fmt: skip
    pd.DataFrame([{"edf_file": "R0.edf", "json_file": "R0.json", "recording_key": "R0", "patient_key": "P1",
                   "edf_sequence": 1, "sex": "male", "cpc_discharge": 2, "days_from_arrest": 1,
                   "recording_duration_seconds": seconds}]).to_csv(root / "metadata.csv", index=False)  # fmt: skip
    dcfg = dataclasses.replace(
        cfg, dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(root / "metadata.csv"))
    )
    metadata.build_patient_tables(dcfg)
    harmonize_patient(dcfg, "P1")
    stage2.run(dcfg, "P1")
    return dcfg


@pytest.fixture
def run3(cfg_pilot, tmp_path):
    c = _dataset(tmp_path, cfg_pilot)
    stage3.run(c, "P1")
    paths = Paths.from_config(c)
    with np.load(paths.connectivity("P1")) as npz:
        arrays = {k: npz[k] for k in npz.files}
    return c, paths, arrays, pd.read_parquet(paths.windows("P1"))


def test_stage3_arrays_align_with_the_window_table(run3):
    c, paths, a, t = run3
    prim, var = t[t["scale"] == "primary"], t[t["scale"] == "variability"]
    assert a["window_id"].tolist() == prim["window_id"].tolist() and len(prim) == 6
    assert a["window_id_var"].tolist() == var["window_id"].tolist() and len(var) == 12
    for b in ("theta_alpha", "delta"):
        assert a[f"z_{b}"].shape == (6, 171) and a[f"z_{b}_halves"].shape == (6, 2, 171)
        assert a[f"z_{b}_var"].shape == (12, 171)
        assert a[f"usable_{b}"].tolist() == prim[f"usable_{b}"].tolist()
        ok = a[f"usable_{b}"]
        assert np.isfinite(a[f"z_{b}"][ok]).all() and np.isnan(a[f"z_{b}"][~ok]).all()
        assert (a[f"n_used_{b}"][ok] == prim[f"n_clean_{b}"].to_numpy()[ok]).all()  # all_clean rule
        assert (a[f"n_used_{b}"][~ok] == 0).all()
    # the 10 s artifact at 130-140 s spoils the 120-180 s window and the 120-150 s window
    assert a["usable_theta_alpha"].tolist() == [True, True, False, True, True, True]
    assert not a["usable_theta_alpha_var"][4] and a["usable_theta_alpha_var"].sum() == 11


def test_stage3_finds_the_planted_coupling(run3):
    c, _, a, t = run3
    ok = a["usable_theta_alpha"]
    w = a["z_theta_alpha"][ok]
    pair = lambda i, j: int(np.flatnonzero((IU[0] == i) & (IU[1] == j))[0])  # noqa: E731
    coupled = [pair(i, j) for i in COUPLED for j in COUPLED if i < j]
    other = [e for e in range(171) if e not in coupled]
    assert w[:, coupled].mean() > 0.3 and abs(w[:, other].mean()) < 0.05
    prim = t[t["scale"] == "primary"]
    frac = prim["frac_edges_above_null"].to_numpy()
    assert np.all(frac[ok] > 0.08) and np.isnan(frac[~ok]).all()
    assert prim["null_gap_ok"].to_numpy()[ok].all()
    assert (
        t.loc[t["scale"] == "variability", "frac_edges_above_null"].isna().all()
    )  # primary scale only
    h = a["z_theta_alpha_halves"][ok]
    assert np.corrcoef(h[:, 0].ravel(), h[:, 1].ravel())[0, 1] > 0.5  # halves see the same coupling
    # surrogates stored for Stage 4: one row per primary window, NaN where unusable
    s = a["surrogates_theta_alpha"]
    assert s.shape == (ok.size, c.connectivity.n_surrogates, 171) and s.dtype == np.float32
    assert np.isfinite(s[ok]).all() and np.isnan(s[~ok]).all()
    # coupling largely destroyed: the shared-sign surrogates keep about 1 / (number of blocks) of a
    # strong coupling (blocks of 12 sub-epochs, about 5 per 60 s window)
    assert abs(float(s[ok][..., coupled].mean())) < 0.35 * float(w[:, coupled].mean())
    assert "surrogates_delta" not in a  # primary band only


def test_stage3_rewrites_the_window_table_with_benchmarks(run3):
    c, paths, a, t = run3
    cols = window_benchmark_columns(["theta_alpha", "delta"])
    assert set(cols) <= set(t.columns)
    prim = t[t["scale"] == "primary"]
    ok = prim["usable_theta_alpha"].to_numpy()
    assert (
        prim["band_power_rel_theta_alpha"].to_numpy()[ok]
        > prim["band_power_rel_delta"].to_numpy()[ok]
    ).all()
    assert np.isnan(prim["amplitude_uv"].to_numpy()[~ok]).all()
    assert prim["mean_dwpli_theta_alpha"].to_numpy()[ok] == pytest.approx(
        a["z_theta_alpha"][ok].mean(axis=1)
    )
    # rerunning is idempotent: same arrays, no duplicated columns
    stage3.run(c, "P1")
    t2 = pd.read_parquet(paths.windows("P1"))
    assert list(t2.columns) == list(t.columns)
    with np.load(paths.connectivity("P1")) as npz:
        np.testing.assert_array_equal(npz["z_theta_alpha"], a["z_theta_alpha"])


def test_stage3_fixed_k_uses_exactly_k(cfg_pilot, tmp_path):
    c = _cfg(
        _dataset(tmp_path, cfg_pilot, seconds=130, artifact=(50.0, 54.0)),
        subepoch_count_rule="fixed_k",
    )
    stage3.run(c, "P1")
    with np.load(Paths.from_config(c).connectivity("P1")) as npz:
        ok = npz["usable_theta_alpha"]
        assert (npz["n_used_theta_alpha"][ok] == 50).all() and (
            npz["n_used_delta"][npz["usable_delta"]] == 24
        ).all()


def test_stage3_refuses_a_grid_that_differs_from_stage2(cfg_pilot, tmp_path):
    c = _dataset(tmp_path, cfg_pilot, seconds=70, artifact=None)
    with pytest.raises(ValueError, match="rerun Stage 2"):
        stage3.run(_cfg(c, clean_subepoch_fraction=0.95), "P1")


def test_stage4_runs_on_stage3_output(run3, fast_topology):
    c, paths, a, _ = run3
    c = _cfg(c, analysis_minutes=4)
    stage4.run(c, "P1")
    with np.load(paths.topology("P1")) as npz:
        assert int(npz["n_windows"]) >= 4 and npz["static_window_id"].size == 4
        assert set(npz["selected_window_id"].tolist()) <= set(
            a["window_id"][a["usable_theta_alpha"]].tolist()
        )
        assert np.isfinite(npz["noise_var_auc_excess_h1"]) and npz[
            "betti_h1_norm_excess"
        ].shape == (1, 101)
        assert bool(npz["cand_has_surrogates"])
        assert np.isfinite(float(npz["cand_noderes_surr_win_auc"]))


def test_spectral_entropy_flat_versus_peaked():
    from eegtda.connectivity.window_benchmarks import spectral_entropy

    rng = np.random.default_rng(6)
    d = SubEpochDesign(2.0, 0.5)
    white = rng.normal(0, 10, (19, 60 * FS))
    t = np.arange(60 * FS) / FS
    sine = np.tile(20 * np.sin(2 * np.pi * 10 * t), (19, 1)) + rng.normal(0, 0.01, (19, 60 * FS))
    h_white = spectral_entropy(white, FS, d, np.arange(59))
    h_sine = spectral_entropy(sine, FS, d, np.arange(59))
    h_pink = spectral_entropy(10 * _pink(rng, 19, 60 * FS, FS), FS, d, np.arange(59))
    assert h_white > 0.97 and h_sine < 0.25 and h_sine < h_pink < h_white
    assert np.isnan(spectral_entropy(np.zeros((19, 60 * FS)), FS, d, np.arange(59)))


def test_stage3_pooled_network_with_balanced_surrogates(cfg_pilot, tmp_path):
    c = _cfg(_dataset(tmp_path, cfg_pilot), analysis_minutes=4)
    stage3.run(c, "P1")
    with np.load(Paths.from_config(c).connectivity("P1")) as npz:
        a = {k: npz[k] for k in npz.files}
    n = c.connectivity.pooled_n_surrogates
    assert a["pn_window_id"].size == 4 and not bool(a["pn_mixed_days"])
    assert set(a["pn_window_id"]) <= set(a["window_id"][a["usable_theta_alpha"]])
    for band in ("ta", "theta", "alpha"):
        assert a[f"pn_{band}_z"].shape == (171,) and a[f"pn_{band}_surrogates"].shape == (n, 171)
        assert a[f"pn_{band}_halves"].shape == (2, 171)
        assert a[f"pn_{band}_half_surrogates"].shape == (2, n, 171)
    pair = lambda i, j: int(np.flatnonzero((IU[0] == i) & (IU[1] == j))[0])  # noqa: E731
    coupled = [pair(i, j) for i in COUPLED for j in COUPLED if i < j]
    z, s = a["pn_ta_z"], a["pn_ta_surrogates"]
    assert z[coupled].mean() > 0.3
    # balanced signs: none of the coupling survives (f = -1 / (K - 1) for a stationary coupling)
    assert abs(float(s[:, coupled].mean())) < 0.03
    assert np.isfinite(a["pn_amplitude"]) and np.isfinite(a["pn_suppression"])
    # close-together windows of one recording, signed coupling, each window's own estimate
    assert a["pn_n_recordings"] == 1 and 4 <= a["pn_span_min"] <= a["pn_recorded_min"]
    assert a["pn_ta_signed"].shape == (171,) and a["pn_ta_signed_halves"].shape == (2, 171)
    assert np.abs(a["pn_ta_signed"]).max() <= 1 and a["pn_ta_windows"].shape == (4, 171)
    assert a["pn_signal"].shape == (14,) and np.isfinite(a["pn_signal_halves"]).all()
    assert a["pn_pair_count"] >= 1 and a["pn_pair_count_halves"].shape == (2,)
    assert a["pn_z_by_freq"].mean() == pytest.approx(z.mean())
    assert a["dl_x"].shape[1:] == (19, 5 * FS) and 0 < len(a["dl_x"]) == len(a["dl_half"]) <= 48
    assert a["dl_spatial"].shape == (28,) and np.isfinite(a["dl_spatial_halves"]).all()
    # Stage 4, Milestone 1 only: readouts in all three bands
    from eegtda.topology.stage import topology_for_patient

    c4 = dataclasses.replace(c, topology=dataclasses.replace(c.topology, legacy_candidates=False))
    r = topology_for_patient(c4, "P1", a)
    for band in ("ta", "theta", "alpha"):
        for k in ("longest_avg", "total_avg", "entropy_avg", "landscape_avg", "count_avg", "maxlog"):
            assert np.isfinite(r[f"m1_{band}_{k}"]) and 0 < r[f"m1_{band}_{k}_p_upper"] <= 1
    assert r["m1_ta_longest_avg_half"].shape == (2,) and r["m1_ta_curve"].shape == (171,)
    # a later run keeps a part only if version and settings are the same (marked values survive)
    old = {k: v if k.endswith("stamp") else np.full_like(np.asarray(v, float), 7)
           for k, v in r.items() if k.startswith(("m1_", "e1_", "dl_"))}  # fmt: skip
    kept = topology_for_patient(c4, "P1", a, old)
    assert (kept["m1_ta_total_avg"] == 7).all() and (kept["dl_entropy"] == 7).all() and (kept["e1_total"] == 7).all()
    fewer = dataclasses.replace(c4, delay=dataclasses.replace(c4.delay, one_electrode_segments=13))
    old["m1_stamp"] = np.array("an older version")
    again = topology_for_patient(fewer, "P1", a, old)
    assert again["m1_ta_total_avg"] == r["m1_ta_total_avg"] and (again["dl_entropy"] == 7).all()
    assert (again["e1_total"] != 7).all() and max(again["e1_n_half"]) <= 13
    assert not any(k.startswith("cand_") for k in r)
    from eegtda.topology import stage as stage4

    stage4.run(c4, "P1")  # the stage entry point too (it logs n_windows)
    with np.load(Paths.from_config(c4).topology("P1")) as t:
        assert int(t["n_windows"]) == 4 and "m1_ta_longest_avg" in t.files


def test_preflight_counts_the_toy_dataset(cfg_pilot, tmp_path, capsys):
    from eegtda.preflight import main

    c = _dataset(tmp_path, cfg_pilot)
    assert main(cfg=c) == 1 and "configs/viking.yaml" in capsys.readouterr().out  # old candidates on
    c = dataclasses.replace(c, topology=dataclasses.replace(c.topology, legacy_candidates=False),
                            connectivity=dataclasses.replace(c.connectivity, n_surrogates=0))  # fmt: skip
    assert main(cfg=c) == 0
    out = capsys.readouterr().out
    assert "EDF files found: <5 of <5" in out and "preflight OK" in out


def test_study_settings_give_the_same_pooled_network_and_leave_stage2_alone(cfg_pilot, tmp_path):
    c = _cfg(_dataset(tmp_path, cfg_pilot), analysis_minutes=4)
    c = dataclasses.replace(c, connectivity=dataclasses.replace(c.connectivity, n_surrogates=0))
    lean = dataclasses.replace(c, topology=dataclasses.replace(c.topology, legacy_candidates=False))
    paths = Paths.from_config(c)
    stage2 = paths.windows("P1").read_bytes()
    stage3.run(lean, "P1")
    a = dict(np.load(paths.connectivity("P1")))
    assert paths.windows("P1").read_bytes() == stage2  # an interrupted rewrite could not be recovered
    stage3.run(c, "P1")
    b = dict(np.load(paths.connectivity("P1")))
    assert "pn_ta_z" in a and "dl_x" in a and "z_theta_alpha" not in a and "z_theta_alpha" in b
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])

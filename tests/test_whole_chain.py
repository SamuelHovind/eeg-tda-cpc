"""From EDF files to the table of what was used, on five small recordings with known answers."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from eegtda import checks, pipeline, preflight
from eegtda.cohort import data_use, metadata
from eegtda.config import Config
from eegtda.paths import Paths
from eegtda.preprocessing import harmonize
from eegtda.topology import m1
from eegtda.topology.graph_topology import EDGES, N_EDGES

from .conftest import EEG_MODERN, _channels
from .edf_writer import write_edf

FS, MIN = 256, 9
NAMES = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def background(rng, sd=8.0):
    x = lfilter([1], [1, -0.95], rng.normal(size=(19, MIN * 60 * FS)), axis=1)
    return x / x.std() * sd


def minute(i):
    return slice(i * 60 * FS, (i + 1) * 60 * FS)


def recordings():
    rng, t = np.random.default_rng(0), np.arange(MIN * 60 * FS) / FS
    a = background(rng)
    drift = np.cumsum(rng.normal(size=t.size)) * 0.01
    early = t < 240
    c3, t7 = NAMES.index("C3"), NAMES.index("T7")
    for f, when in ((10, early), (2, ~early)):  # T7 follows C3: in alpha in the first half, in delta in the second
        a[c3] += 15 * np.sin(2 * np.pi * f * t + drift) * when
        a[t7] += 15 * np.sin(2 * np.pi * f * t + drift - 1.2) * when
    a[:, ~early] *= 2  # and twice the amplitude
    dirty = background(rng)
    hum = np.sin(2 * np.pi * 50 * t)
    dirty[4, minute(1)] = 7.0  # flat
    dirty[5, minute(2)][:: 2 * FS] += 3000  # very high
    dirty[:, minute(3)] += 60 * np.sin(2 * np.pi * 36 * t[minute(3)] + rng.uniform(0, 6, (19, 1)))  # as fast as muscle
    dirty[:, minute(4)] += 200 * hum[minute(4)]  # strong mains
    dirty[:, minute(5)] += 20 * hum[minute(5)]  # weak mains: the filter takes it out
    quiet = background(rng, 1.0) + rng.normal(size=t.size) * 40  # suppressed, with a disturbed reference
    quiet[NAMES.index("F8")] += background(rng, 80.0)[0]  # and one loose electrode, which the average reference spreads
    return {"a": a, "a_mV": a / 1000, "dirty": dirty, "quiet": quiet, "short": background(rng)[:, : 3 * 60 * FS]}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root, rows = tmp_path_factory.mktemp("edf"), []
    for i, (k, x) in enumerate(recordings().items()):
        unit, order = "mV" if "mV" in k else "uV", list(range(19)) if i % 2 else list(range(18, -1, -1))
        write_edf(root / f"{k}.edf", [(NAMES[c], float(FS), x[c]) for c in order], dim=unit)
        js = _channels([NAMES[c] for c in order], float(FS), unit, x.shape[1] / FS)
        (root / f"{k}.json").write_text(json.dumps({"channels": js}))
        rows.append({"edf_file": f"{k}.edf", "json_file": f"{k}.json", "recording_key": k, "patient_key": k, "edf_sequence": 1,
                     "sex": "male", "cpc_discharge": 1, "days_from_arrest": 1, "recording_duration_seconds": x.shape[1] / FS})  # fmt: skip
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
    return root


@pytest.fixture
def small(cfg: Config, data, tmp_path) -> Config:
    return dataclasses.replace(
        cfg, root=tmp_path / "run", analysis_minutes=8,
        dataset=dataclasses.replace(cfg.dataset, metadata_csv=str(data / "metadata.csv")),
        connectivity=dataclasses.replace(cfg.connectivity, n_surrogates=19),
        delay=dataclasses.replace(cfg.delay, one_electrode_segments=2, one_electrode_points=40, n_points=40))  # fmt: skip


def test_known_answers(small):
    for s in range(5):
        pipeline.run_stage(s, small, resume=s > 0)
    paths = Paths.from_config(small)
    w = {k: pd.read_parquet(paths.windows(k)) for k in ("a", "a_mV", "dirty", "quiet")}
    assert w["a"]["usable"].all() and w["quiet"]["usable"].all() and len(w["a"]) == MIN
    flags = w["dirty"]["artifact_flags"].fillna("").tolist()
    bad = {1: "flatline", 2: "extreme_amplitude", 3: "high_frequency", 4: "line_noise"}
    for i, f in enumerate(flags):
        assert (bad[i] in f and not w["dirty"]["usable"][i]) if i in bad else w["dirty"]["usable"][i], (i, f)
    assert (w["quiet"]["suppression_fraction"] > 0.9).all() and (w["a"]["suppression_fraction"] < 0.1).all()

    a, b = (dict(np.load(paths.connectivity(k))) for k in ("a", "a_mV"))
    assert np.allclose(a["pn_ta_z"], b["pn_ta_z"], atol=0.01) and np.allclose(a["pn_signal"], b["pn_signal"], atol=0.02)
    pair = int(np.flatnonzero((EDGES == (NAMES.index("T7"), NAMES.index("C3"))).all(axis=1))[0])
    first, second = a["pn_ta_halves"][:, pair]
    d1, d2 = a["pn_delta_halves"][:, pair]
    assert first > 0.1 > 0.03 > second and d2 > 0.1 > 0.03 > d1, (first, second, d1, d2)  # mean over the band: one frequency is little
    louder = a["pn_signal_halves"][1, 0] - a["pn_signal_halves"][0, 0]
    seg = [a["dl_x"][a["dl_half"] == i].astype(float).std() for i in (0, 1)]
    assert 0.5 < louder < 0.9 and seg[1] > 1.7 * seg[0]  # log 2 = 0.69

    use = data_use.processing(small, 0.5)
    assert use["selected patients"]["total"] == "5" and use["minutes"]["used in the analysis"] == "16"
    p = {k.split(" at least")[0]: v for k, v in use["selected patients"].items()}
    assert {"ANALYSED", "suppressed", "fewer than 8 usable minutes"} <= set(p) and set(p.values()) <= {"5", "<5", "*"}

    c = checks.before_the_test(small, 0.5)  # the checks read what the stages really save
    assert len(c) == 5 and c["steady lag: pooled coupling / mean of single minutes"] == "too few patients with coupling"
    m = list(checks.minutes_and_days(small, 0.5).values())
    assert m[0]["day 1"].startswith("5 ") and m[1]["8 minutes"].startswith("<5") and m[1]["20 minutes"].startswith("0")


def test_a_patient_lost_in_stage_1_comes_back(small, monkeypatch):
    pipeline.run_stage(0, small)
    real = harmonize.harmonize_recording

    def broken(cfg, src, *args):
        if "quiet" in str(src):
            raise OSError("drive gone")
        return real(cfg, src, *args)

    monkeypatch.setattr(harmonize, "harmonize_recording", broken)
    for s in (1, 2):
        pipeline.run_stage(s, small, resume=True)
    assert pipeline.count_done(small, 2) == 4 and len(pipeline.failed_ids(small)) == 1 and pipeline.unfinished(small) == 4
    monkeypatch.setattr(harmonize, "harmonize_recording", real)
    for s in (1, 2):
        pipeline.run_stage(s, small, resume=True)
    assert pipeline.count_done(small, 2) == 5 and not pipeline.failed_ids(small)
    assert len(pd.read_parquet(Paths.from_config(small).windows("quiet"))) == MIN


def test_a_file_listed_for_two_patients_is_used_for_none(small, data, tmp_path, capsys):
    t = pd.read_csv(data / "metadata.csv")
    t.loc[t["patient_key"] == "quiet", ["edf_file", "json_file"]] = ["a.edf", "a.json"]
    for k in (*t["edf_file"].unique(), *t["json_file"].unique()):
        (tmp_path / k).symlink_to(data / k)
    t.to_csv(tmp_path / "metadata.csv", index=False)
    c = dataclasses.replace(small, dataset=dataclasses.replace(small.dataset, metadata_csv=str(tmp_path / "metadata.csv")),
                            cohort=dataclasses.replace(small.cohort, max_problem_share=0.5))  # fmt: skip
    pipeline.run_stage(0, c)
    assert metadata.eligible_ids(c) == ["a_mV", "dirty", "short"]
    assert data_use.selection(c)["files"]["EDF listed for several patients"] == "<5"
    preflight.main(cfg=c)
    assert "more than one patient" in capsys.readouterr().out


def test_an_electrode_flat_from_start_to_end_is_reported(small, data, tmp_path):
    x = recordings()["a"]
    x[NAMES.index("Cz")] = 0  # as when Cz was the reference
    write_edf(tmp_path / "ref.edf", [(NAMES[c], float(FS), x[c]) for c in range(19)], dim="uV")
    t = pd.read_csv(data / "metadata.csv").iloc[:2].copy()
    t.loc[t.index[0], ["edf_file", "json_file"]] = ["ref.edf", "a.json"]
    for k in ("a.json", *t.iloc[1][["edf_file", "json_file"]]):
        (tmp_path / k).symlink_to(data / k)
    t.to_csv(tmp_path / "metadata.csv", index=False)
    c = dataclasses.replace(small, dataset=dataclasses.replace(small.dataset, metadata_csv=str(tmp_path / "metadata.csv")))
    for s in (0, 1, 2):
        pipeline.run_stage(s, c, resume=s > 0)
    assert data_use.flat_all_the_time(c) == (1, 2) and "LOOK: <5" in data_use.flat_warning(c)
    assert not pd.read_parquet(Paths.from_config(c).windows("a"))["usable"].any()


def test_delta_is_left_out_when_a_half_has_too_few_pieces(cfg):
    from eegtda.connectivity import stage

    rng = np.random.default_rng(0)
    block = lambda n, f: {k: abs(rng.normal(size=(n, N_EDGES, f))) + (k == "ba") for k in ("b1", "b2", "ba")}  # noqa: E731
    f = np.arange(4, 13.1, 0.5)
    rows = pd.DataFrame({"window_id": range(8), "days_from_arrest": 1.0, "amplitude_rms_uv": 9.0, "suppression_fraction": 0.0,
                         "start_s": np.arange(8) * 60.0, "stop_s": np.arange(1, 9) * 60.0})  # fmt: skip
    for blocks, there in (([1, 1], False), ([3, 1], False), ([2] * 8, True)):
        out = stage.network_arrays(cfg, "p", rows, {"n_recordings": 1.0}, [block(6, f.size) for _ in range(8)],
                                   [np.ones((19, f.size))] * 8, f, [block(n, 5) for n in blocks])  # fmt: skip
        assert ("pn_delta_z" in out) is there and "pn_ta_z" in out


def test_overlapping_files_are_counted(small, data, tmp_path):
    t = pd.read_csv(data / "metadata.csv")
    t = t[t["patient_key"].isin(["a", "a_mV"])].assign(patient_key="one", edf_sequence=[1, 2])  # both start at the same time
    t.to_csv(tmp_path / "metadata.csv", index=False)
    for k in (*t["edf_file"], *t["json_file"]):
        (tmp_path / k).symlink_to(data / k)
    c = dataclasses.replace(small, dataset=dataclasses.replace(small.dataset, metadata_csv=str(tmp_path / "metadata.csv")))
    pipeline.run_stage(0, c)
    rec = metadata.index_recordings(c).sort_values("file_order")
    print(rec[["analysed", "gap_from_previous_s"]])
    assert data_use._overlapping(rec).tolist() == [False, True]


def test_a_restart_needs_no_new_disk_space(small, monkeypatch, capsys):
    import shutil

    free = shutil.disk_usage("/")._replace(free=10.02e9)  # the 10 GB reserve and hardly more
    monkeypatch.setattr(shutil, "disk_usage", lambda p: free)
    assert preflight.main(cfg=small) == 1 and "not enough free disk" in capsys.readouterr().out
    big = Paths.from_config(small).interim / "harmonized" / "x.npy"
    big.parent.mkdir(parents=True)
    with open(big, "wb") as f:
        f.truncate(30_000_000)
    assert preflight.main(cfg=small) == 0


def test_the_halves_of_the_loops_are_the_halves_of_the_recording():
    rng = np.random.default_rng(0)
    ring = np.zeros(N_EDGES)
    nodes = [0, 1, 6, 11, 16, 18, 17, 12, 7, 2]  # neighbours along the rim
    for p, q in zip(nodes, nodes[1:] + nodes[:1]):
        ring[(EDGES == (min(p, q), max(p, q))).all(axis=1)] = 0.2
    noise = lambda n: 0.01 * rng.normal(size=(n, N_EDGES))  # noqa: E731
    conn = {}
    for b in ("ta", "theta", "alpha", "delta"):
        conn.update({f"pn_{b}_z": ring + noise(1)[0], f"pn_{b}_surrogates": noise(9), f"pn_{b}_halves": noise(2) + [ring, 0 * ring],
                     f"pn_{b}_half_surrogates": noise(18).reshape(2, 9, -1)})  # fmt: skip
    out = m1.patient_readouts(conn, rng)
    first, second = out["m1_ta_longest_avg_half"]
    assert first > second + 0.3 and out["m1_ta_longest_avg"] > second + 0.3
    assert out["m1_ta_longest_avg"] > out["m1_dist_longest_avg"] + 0.1  # the main band keeps rings of neighbours


def test_modern_labels_are_the_same_19():
    assert sorted(EEG_MODERN) == sorted(NAMES)

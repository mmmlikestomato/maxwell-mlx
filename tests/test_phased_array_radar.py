"""Checks that the saved phased-array FDTD data reproduces the reported detections."""

import base64
import json
import runpy
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
payload = json.loads((ROOT / "benchmarks/phased_array_radar.json").read_text(encoding="utf-8"))
sim = runpy.run_path(str(ROOT / "examples/06_phased_array_radar.py"))


def receiver_traces(data):
    raw = zlib.decompress(base64.b64decode(data["receiver_traces_zlib_base64"]))
    return np.frombuffer(raw, dtype="<f4").reshape(data["metadata"]["trace_shape"])


def test_saved_scan_recovers_three_targets():
    traces = receiver_traces(payload)
    assert traces.shape == (19, sim["N_STEPS"], sim["N_ELEMENTS"])
    assert np.isfinite(traces).all()
    energy, db, detections = sim["beamform_map"](traces)
    assert energy.shape == (19, len(sim["RANGES_M"]))
    saved = np.asarray(payload["energy"])
    np.testing.assert_allclose(energy / energy.max(), saved / saved.max(), rtol=2e-3, atol=1e-5)
    np.testing.assert_allclose(db, np.asarray(payload["relative_db"]), atol=0.02)
    assert len(detections) == 3
    by_angle = {round(d["angle_deg"]): d for d in detections}
    for target in payload["targets"]:
        found = by_angle[round(target["angle_deg"])]
        assert abs(found["range_m"] - target["range_m"]) <= 0.11


def test_array_focus_delays_are_coherent_at_focus():
    for angle in sim["ANGLES_DEG"]:
        theta = np.deg2rad(angle)
        px = sim["ARRAY_X"] + sim["MAX_RANGE"] * np.cos(theta)
        py = sim["MAX_RANGE"] * np.sin(theta)
        distances = np.hypot(px - sim["ARRAY_X"], py - sim["ELEMENT_Y"])
        residual = sim["focus_delays"](float(angle)) + distances
        np.testing.assert_allclose(residual, residual.mean(), atol=1e-12)


def test_saved_field_capture_is_broadside_and_complete():
    saved = np.load(ROOT / "benchmarks/phased_array_field_frames.npz")
    assert float(saved["angle_deg"]) == 0.0
    assert saved["frames"].shape == (58, 501, 361)
    assert saved["frames"].dtype == np.float16


def test_mlx_sources_match_numpy_delays_and_taper():
    times = (np.arange(sim["N_STEPS"]) + 0.5) * sim["GRID"].dt
    for angle in (-36.0, 0.0, 24.0):
        sources = sim["transmit_sources"](angle)
        assert [src.iy for src in sources] == list(sim["ELEMENT_IY"])
        for src, delay, weight in zip(sources, sim["focus_delays"](angle), sim["ARRAY_WINDOW"]):
            expected = sim["PULSE"].sample(times - delay) * weight
            np.testing.assert_allclose(src.waveform.sample(times), expected, atol=1e-12)


def test_metal_replay_matches_numpy_scan():
    metal = json.loads((ROOT / "benchmarks/phased_array_radar_metal.json").read_text())
    reference = receiver_traces(payload).astype(np.float64)
    replay = receiver_traces(metal).astype(np.float64)
    assert metal["scan_angles_deg"] == payload["scan_angles_deg"]
    assert replay.shape == reference.shape
    assert np.linalg.norm(replay - reference) / np.linalg.norm(reference) < 2e-6
    _, _, peaks = sim["beamform_map"](replay)
    for saved in (payload, metal):
        np.testing.assert_allclose(
            [(p["angle_deg"], p["range_m"], p["relative_db"]) for p in peaks],
            [(p["angle_deg"], p["range_m"], p["relative_db"]) for p in saved["detections"]],
            atol=1e-4,
        )

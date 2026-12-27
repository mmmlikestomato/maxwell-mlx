import runpy
from pathlib import Path

import numpy as np

a = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/antenna.py"))


def test_array_and_image_factor():
    ref = a["reference"]
    np.testing.assert_allclose(ref(-30), ref(30)[::-1], atol=1e-13)
    assert ref(0).argmax() == 900
    assert ref(0)[0] < 1e-25
    w = a["weights"](30)
    np.testing.assert_allclose(w[1:] / w[:-1], -1j, atol=1e-14)
    # Continuous first array null at sin(theta)=2/N.
    assert ref(0)[1045] < 1e-5


def test_steering_from_numerical_fields():
    ez = a["solve"](16).fields["Ez"]
    assert ez.shape == (161, 161, 8)
    assert np.max(abs(ez[80])) < 1e-8 * np.max(abs(ez))
    far = a["far_field"](ez, 16)
    for steer in (-30, 0, 30):
        p = a["power"](far @ a["weights"](steer))
        ref = a["reference"](steer)
        assert np.max(abs(p - ref)) < 0.05
        measured, expected = a["metrics"](p), a["metrics"](ref)
        assert abs(measured["peak_deg"] - expected["peak_deg"]) < 0.5
        assert abs(measured["hpbw_deg"] - expected["hpbw_deg"]) < 1
        assert abs(measured["sidelobe_db"] - expected["sidelobe_db"]) < 0.5

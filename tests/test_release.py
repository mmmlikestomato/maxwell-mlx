import pytest

from maxwell_mlx.studio.model import TEMPLATES, template, validate, validate_structure


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_release_library(name):
    d = template(name)
    validate(d)
    d["objects"].clear()
    assert template(name)["objects"]
    bad = template(name) | {"sx": d["nx"] - 1}
    validate_structure(bad)
    with pytest.raises(ValueError):
        validate(bad)


def test_release_template_boundary():
    with pytest.raises(ValueError):
        template("../weak")
    with pytest.raises(ValueError):
        validate_structure(
            template("weak")
            | {"objects": [{"kind": "bad", "x": 2, "y": 1, "w": 2, "h": 4, "n": 1.5}]}
        )


def test_first_interior_cell_pec_vs_cpml():
    validate(template("pec") | {"sx": 1})
    with pytest.raises(ValueError):
        validate(template("guide") | {"sx": 1})

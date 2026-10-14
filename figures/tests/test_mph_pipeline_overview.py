"""Small deterministic checks for the cross-domain pipeline's scientific adapter."""

import numpy as np
import pytest

from figures.mph_pipeline_overview import (
    RBC_FILE, _feature_panel, _horizontal_view, landscape_integrals, load_rbc_feature_csv,
    placeholder_rbc_features,
)
from figures.ds.bifiltration_panels import project_vertices


def test_parameter_area_integral_on_non_square_grid():
    # The quadrature area must be 10*6, not the 4*3 pixel count.
    values = np.stack([np.full((4, 3), 3.0), np.ones((4, 3))])
    np.testing.assert_allclose(landscape_integrals(values, (0, 10), (2, 8)), [180, 60])


def test_reversing_natural_curvature_does_not_negate_integral():
    values = np.arange(24, dtype=float).reshape(2, 3, 4)
    np.testing.assert_allclose(
        landscape_integrals(values, (0, 50), (0, 50)),
        landscape_integrals(values[:, :, ::-1], (0, 50), (0, 50)),
    )


@pytest.mark.parametrize("values,bounds", [
    (np.empty((2, 0, 3)), (0, 50)),
    (np.full((2, 3, 4), np.nan), (0, 50)),
    (-np.ones((2, 3, 4)), (0, 50)),
    (np.ones((2, 3, 4)), (50, 0)),
])
def test_invalid_quadrature_input_rejected(values, bounds):
    with pytest.raises(ValueError):
        landscape_integrals(values, (0, 50), bounds)


def _csv(tmp_path, body):
    path = tmp_path / "features.csv"
    path.write_text("sample_id,class,loop_score_1,loop_score_2,is_example\n" + body)
    return path


VALID_ROWS = "000136,discocyte,4,2,true\n000030,stomatocyte I,8,1,false\n000031,stomatocyte II,7,1,false\n000044,spherocyte,1,0.1,false\n"


def test_csv_preserves_identifiers_merges_classes_and_uses_supplied_scores(tmp_path):
    rows = load_rbc_feature_csv(_csv(tmp_path, VALID_ROWS))
    assert rows[0]["sample_id"] == RBC_FILE
    assert rows[0]["is_example"]
    assert rows[0]["loop_score_2"] == 2
    assert rows[1]["class"] == rows[2]["class"] == "stomatocyte"


@pytest.mark.parametrize("replacement", [
    ("4,2,true", "1,2,true"),
    ("4,2,true", "nan,2,true"),
    ("4,2,true", "4,2,false"),
    ("000136", "136"),
    ("000030", "000031"),
    ("spherocyte", "echinocyte"),
])
def test_invalid_or_incompatible_collaborator_rows_rejected(tmp_path, replacement):
    with pytest.raises(ValueError):
        load_rbc_feature_csv(_csv(tmp_path, VALID_ROWS.replace(*replacement)))


def test_placeholder_is_repeatable_and_highlight_uses_computed_integrals():
    scores = np.array([3867.5, 553.1])
    rows = placeholder_rbc_features(scores)
    assert rows == placeholder_rbc_features(scores)
    example = [row for row in rows if row["is_example"]]
    assert len(example) == 1
    np.testing.assert_array_equal([example[0]["loop_score_1"], example[0]["loop_score_2"]], scores)
    assert all(row["sample_id"].startswith("SYNTHETIC-") for row in rows if not row["is_example"])
    assert all(0 <= row["loop_score_2"] <= row["loop_score_1"] for row in rows)


def test_horizontal_camera_is_rigid_and_aligns_shaft():
    rng = np.random.default_rng(4)
    vertices = rng.normal(size=(100, 3)) * [7, .8, .2]
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    vertices = vertices @ rotation + [5, 2, 4]
    projected = project_vertices(vertices, _horizontal_view(vertices))
    np.testing.assert_allclose(np.linalg.norm(np.diff(projected, axis=0), axis=1),
                               np.linalg.norm(np.diff(vertices, axis=0), axis=1), atol=1e-12)
    assert np.var(projected[:, 0]) > 20 * np.var(projected[:, 1])
    assert abs(np.cov(projected.T)[0, 1]) < 1e-12


def test_real_feature_data_have_no_synthetic_regions_and_retain_zero_scores(tmp_path):
    import matplotlib.pyplot as plt
    rows = load_rbc_feature_csv(_csv(tmp_path, VALID_ROWS.replace("1,0.1,false", "1,0,false")))
    fig, ax = plt.subplots()
    display = _feature_panel(ax, rows, is_placeholder=False)
    assert len(ax.patches) == 0
    assert display["background_is_placeholder"] is False
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "symlog"
    assert sum(len(collection.get_offsets()) for collection in ax.collections) == len(rows)
    assert ax.get_ylim()[0] == 0
    plt.close(fig)

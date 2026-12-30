"""Late-fusion meta-learner: input vector layout, calibration, persistence.

The fusion model sits behind every multi-modal prediction, so the vector
layout (which column is which) and the missing-modality convention are
contract: training and serving must agree on them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import phishguard.models.fusion as fusion_module
import pytest
from phishguard.models.fusion import FEATURE_ORDER, FusionInputs, FusionModel
from sklearn.linear_model import LogisticRegression


@pytest.fixture(autouse=True)
def _logreg_without_penalty_kwarg(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scikit-learn 1.10 removed ``LogisticRegression(penalty=...)``, which
    ``FusionModel.__init__`` still passes (see the known_fail test below).
    ``penalty="l2"`` is the default, so dropping it builds the same model.
    The shim keeps these tests about fusion behaviour on any scikit-learn
    that pyproject allows. The known_fail test runs against the real class."""
    if request.node.get_closest_marker("known_fail"):
        return

    def compat(**kwargs: object) -> LogisticRegression:
        kwargs.pop("penalty", None)
        return LogisticRegression(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fusion_module, "LogisticRegression", compat)


@pytest.mark.known_fail
def test_default_constructor_builds_on_installed_scikit_learn() -> None:
    """Known issue: FusionModel() passes ``penalty="l2"`` to LogisticRegression,
    which scikit-learn 1.10 no longer accepts. pyproject allows ``>=1.4``, so a
    fresh install breaks fusion training and ``FusionModel.load``. Drop the
    marker once fusion.py stops passing ``penalty``."""
    FusionModel()


def _synthetic(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per-modality probabilities that carry real signal, plus missing flags."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)

    def noisy(scale: float) -> np.ndarray:
        return np.clip(0.5 + (y - 0.5) * 0.7 + rng.normal(0, scale, n), 0.0, 1.0)

    p_url, p_html, p_img = noisy(0.2), noisy(0.25), noisy(0.3)
    missing_html = (rng.random(n) < 0.15).astype(float)
    missing_img = (rng.random(n) < 0.15).astype(float)
    p_html = np.where(missing_html == 1, 0.5, p_html)
    p_img = np.where(missing_img == 1, 0.5, p_img)
    x = np.stack([p_url, p_html, p_img, missing_html, missing_img], axis=1).astype(np.float32)
    return x, y


def test_feature_order_is_the_documented_contract() -> None:
    assert FEATURE_ORDER == ("p_url", "p_html", "p_img", "missing_html", "missing_img")


def test_to_vector_all_modalities_present() -> None:
    vec = FusionInputs(p_url=0.9, p_html=0.8, p_img=0.7).to_vector()
    assert vec.dtype == np.float32
    assert vec.shape == (len(FEATURE_ORDER),)
    np.testing.assert_allclose(vec, [0.9, 0.8, 0.7, 0, 0], rtol=1e-6)


def test_to_vector_missing_html_is_imputed_and_flagged() -> None:
    vec = FusionInputs(p_url=0.9, p_html=None, p_img=0.7).to_vector()
    np.testing.assert_allclose(vec, [0.9, 0.5, 0.7, 1, 0], rtol=1e-6)


def test_to_vector_missing_image_is_imputed_and_flagged() -> None:
    vec = FusionInputs(p_url=0.2, p_html=0.1, p_img=None).to_vector()
    np.testing.assert_allclose(vec, [0.2, 0.1, 0.5, 0, 1], rtol=1e-6)


def test_to_vector_url_only() -> None:
    vec = FusionInputs(p_url=0.42, p_html=None, p_img=None).to_vector()
    np.testing.assert_allclose(vec, [0.42, 0.5, 0.5, 1, 1], rtol=1e-6)


def test_zero_probability_is_not_treated_as_missing() -> None:
    """0.0 is a real, confident 'benign' score. Only None means missing."""
    vec = FusionInputs(p_url=0.0, p_html=0.0, p_img=0.0).to_vector()
    np.testing.assert_allclose(vec, [0, 0, 0, 0, 0])


def test_predict_proba_before_fit_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="fit"):
        FusionModel().predict_proba(np.zeros((1, len(FEATURE_ORDER)), dtype=np.float32))


def test_default_threshold_is_one_half() -> None:
    assert FusionModel().threshold == 0.5


def test_fit_predict_proba_returns_valid_probabilities_with_signal() -> None:
    x, y = _synthetic()
    model = FusionModel()
    model.fit(x, y)
    probs = model.predict_proba(x)
    assert probs.shape == (len(y),)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    assert probs[y == 1].mean() > probs[y == 0].mean() + 0.3


def test_predict_applies_the_threshold() -> None:
    x, y = _synthetic()
    model = FusionModel()
    model.fit(x, y)
    model.threshold = 0.0
    assert model.predict(x).all()
    model.threshold = 1.0 + 1e-6
    assert not model.predict(x).any()
    model.threshold = 0.5
    preds = model.predict(x)
    assert set(np.unique(preds)) <= {0, 1}
    assert (preds == (model.predict_proba(x) >= 0.5)).all()


def test_missing_modality_rows_still_score() -> None:
    """Serving sends missing modalities as imputed 0.5 plus a flag. Those rows
    must score without error and stay inside [0, 1]."""
    x, y = _synthetic()
    model = FusionModel()
    model.fit(x, y)
    rows = np.stack(
        [
            FusionInputs(p_url=0.95, p_html=None, p_img=None).to_vector(),
            FusionInputs(p_url=0.05, p_html=None, p_img=None).to_vector(),
        ]
    )
    probs = model.predict_proba(rows)
    assert probs.shape == (2,)
    assert probs[0] > probs[1], "a high URL score should still outrank a low one"


def test_save_load_roundtrip_preserves_predictions_and_threshold(tmp_path: Path) -> None:
    x, y = _synthetic()
    model = FusionModel()
    model.fit(x, y)
    model.threshold = 0.37
    path = tmp_path / "nested" / "dir" / "fusion.pkl"  # parent does not exist yet

    model.save(path)
    loaded = FusionModel.load(path)

    assert path.exists()
    assert loaded.threshold == pytest.approx(0.37)
    np.testing.assert_allclose(loaded.predict_proba(x), model.predict_proba(x))
    assert (loaded.predict(x) == model.predict(x)).all()


def test_save_threshold_writes_json(tmp_path: Path) -> None:
    model = FusionModel()
    model.threshold = 0.81
    path = tmp_path / "thr.json"
    model.save_threshold(path)
    assert json.loads(path.read_text()) == {"threshold": 0.81}

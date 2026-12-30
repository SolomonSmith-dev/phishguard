"""Fusion training: input assembly and decision-threshold selection.

``pick_threshold`` decides how many phish the shipped service lets through, so
its recall guarantee is tested directly, not only through a full training run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import phishguard.models.fusion as fusion_module
import pytest
from phishguard.models.fusion import FEATURE_ORDER, FusionModel
from phishguard.training.train_fusion import load_xy, pick_threshold, train
from sklearn.linear_model import LogisticRegression

_CFG_INPUTS = {"url_prob_col": "u", "html_prob_col": "h", "img_prob_col": "i"}


@pytest.fixture()
def logreg_without_penalty_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Work around scikit-learn 1.10 rejecting ``LogisticRegression(penalty=...)``.
    See the known_fail test in test_fusion.py. ``penalty="l2"`` is the default."""

    def compat(**kwargs: object) -> LogisticRegression:
        kwargs.pop("penalty", None)
        return LogisticRegression(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fusion_module, "LogisticRegression", compat)


def _write_split(path: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)

    def col(scale: float) -> np.ndarray:
        return np.clip(0.5 + (y - 0.5) * 0.7 + rng.normal(0, scale, n), 0.0, 1.0)

    df = pd.DataFrame({"u": col(0.2), "h": col(0.25), "i": col(0.3), "is_phish": y})
    df.loc[rng.random(n) < 0.2, "h"] = np.nan
    df.loc[rng.random(n) < 0.2, "i"] = np.nan
    df.to_parquet(path, index=False)


def test_load_xy_assembles_columns_in_feature_order(tmp_path: Path) -> None:
    path = tmp_path / "f.parquet"
    pd.DataFrame(
        {
            "u": [0.9, 0.1],
            "h": [0.8, np.nan],
            "i": [np.nan, 0.2],
            "is_phish": [1, 0],
        }
    ).to_parquet(path, index=False)

    x, y = load_xy(str(path), {"inputs": _CFG_INPUTS})

    assert x.dtype == np.float32
    assert x.shape == (2, len(FEATURE_ORDER))
    # columns: p_url, p_html, p_img, missing_html, missing_img
    np.testing.assert_allclose(x[0], [0.9, 0.8, 0.5, 0, 1], rtol=1e-6)
    np.testing.assert_allclose(x[1], [0.1, 0.5, 0.2, 1, 0], rtol=1e-6)
    assert y.tolist() == [1, 0]
    assert y.dtype.kind == "i"


def test_load_xy_matches_serving_vector_layout(tmp_path: Path) -> None:
    """Training rows and the serving-time FusionInputs vector must agree."""
    from phishguard.models.fusion import FusionInputs

    path = tmp_path / "f.parquet"
    pd.DataFrame({"u": [0.3], "h": [np.nan], "i": [0.6], "is_phish": [0]}).to_parquet(path)

    x, _ = load_xy(str(path), {"inputs": _CFG_INPUTS})

    served = FusionInputs(p_url=0.3, p_html=None, p_img=0.6).to_vector()
    np.testing.assert_allclose(x[0], served, rtol=1e-6)


def test_pick_threshold_f1_separates_a_separable_set() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr = pick_threshold(y, probs, min_recall=0.95, mode="f1")
    assert 0.3 < thr <= 0.7
    assert ((probs >= thr).astype(int) == y).all()


def _recall_at(y: np.ndarray, probs: np.ndarray, thr: float) -> float:
    return float(((probs >= thr) & (y == 1)).sum() / (y == 1).sum())


def test_pick_threshold_honours_min_recall_on_overlapping_scores() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    probs = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, 0.2, 2000), 0, 1)

    thr = pick_threshold(y, probs, min_recall=0.95, mode="precision_at_recall")

    assert _recall_at(y, probs, thr) >= 0.95
    # A stricter recall target can only lower (or keep) the threshold.
    stricter = pick_threshold(y, probs, min_recall=0.99, mode="precision_at_recall")
    assert stricter <= thr
    assert _recall_at(y, probs, stricter) >= 0.99


def test_pick_threshold_unreachable_recall_falls_back_to_half() -> None:
    y = np.array([0, 1, 0, 1])
    probs = np.array([0.2, 0.9, 0.3, 0.8])
    assert pick_threshold(y, probs, min_recall=1.5, mode="precision_at_recall") == 0.5


def test_pick_threshold_returns_a_float() -> None:
    y = np.array([0, 1, 0, 1])
    probs = np.array([0.2, 0.9, 0.3, 0.8])
    assert isinstance(pick_threshold(y, probs, min_recall=0.5, mode="f1"), float)


def _train_cfg(tmp_path: Path) -> dict[str, Any]:
    for name, seed in (("train", 1), ("val", 2), ("test", 3)):
        _write_split(tmp_path / f"{name}.parquet", 240, seed)
    return {
        "seed": 7,
        "data": {
            "fusion_train": str(tmp_path / "train.parquet"),
            "fusion_val": str(tmp_path / "val.parquet"),
            "fusion_test": str(tmp_path / "test.parquet"),
        },
        "inputs": _CFG_INPUTS,
        "decision_threshold": {"optimize_for": "f1", "min_recall": 0.95},
        "artifacts": {
            "model_path": str(tmp_path / "out" / "fusion_model.pkl"),
            "threshold_path": str(tmp_path / "out" / "fusion_threshold.json"),
        },
    }


@pytest.mark.usefixtures("logreg_without_penalty_kwarg")
def test_train_writes_loadable_model_and_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _train_cfg(tmp_path)

    train(cfg)

    meta = json.loads(Path(cfg["artifacts"]["threshold_path"]).read_text())
    assert meta["feature_order"] == list(FEATURE_ORDER)
    assert 0.0 <= meta["threshold"] <= 1.0

    model = FusionModel.load(Path(cfg["artifacts"]["model_path"]))
    assert model.threshold == pytest.approx(meta["threshold"])
    x, y = load_xy(cfg["data"]["fusion_test"], cfg)
    probs = model.predict_proba(x)
    assert probs[y == 1].mean() > probs[y == 0].mean()

    out = capsys.readouterr().out
    assert "val   AUC=" in out and "test  AUC=" in out and "saved ->" in out


@pytest.mark.usefixtures("logreg_without_penalty_kwarg")
def test_train_is_deterministic_for_a_fixed_seed(tmp_path: Path) -> None:
    cfg = _train_cfg(tmp_path)
    train(cfg)
    first = json.loads(Path(cfg["artifacts"]["threshold_path"]).read_text())
    train(cfg)
    second = json.loads(Path(cfg["artifacts"]["threshold_path"]).read_text())
    assert first == second

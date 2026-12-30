"""Dataset construction: label handling, splits, and the Tranco probe boundary.

Complements ``test_label_polarity.py`` (which locks the polarity of one helper)
by testing the whole path from a raw PhiUSIIL CSV to the saved splits. The
benign Tranco probe must stay out of every training split (AGENTS.md).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import phishguard.data.load as load
import pytest


@pytest.fixture()
def data_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    monkeypatch.setattr(load, "RAW", raw)
    monkeypatch.setattr(load, "PROCESSED", processed)
    return raw, processed


def _phiusiil_csv(path: Path, n_each: int = 60) -> None:
    """PhiUSIIL polarity: raw label 1 = legitimate, 0 = phishing."""
    rows = [(f"https://legit{i}.example.org/page", 1) for i in range(n_each)]
    rows += [(f"http://phish{i}.example.tk/login.php", 0) for i in range(n_each)]
    pd.DataFrame(rows, columns=["URL", "label"]).assign(Title="t").to_csv(path, index=False)


def _tranco_csv(path: Path, n: int = 30) -> None:
    pd.DataFrame({"rank": range(1, n + 1), "domain": [f"top{i}.com" for i in range(n)]}).to_csv(
        path, header=False, index=False
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Phishing ", 1),
        ("MALICIOUS", 1),
        ("bad", 1),
        ("  BENIGN", 0),
        ("Safe", 0),
        ("good", 0),
        ("maybe", -1),
        ("", -1),
        (None, -1),
        (2, -1),
    ],
)
def test_normalize_label_variants_and_unknowns(raw: object, expected: int) -> None:
    assert load._normalize_phiusiil_label(raw) == expected


def test_ensure_dirs_creates_both_folders(data_dirs: tuple[Path, Path]) -> None:
    raw, processed = data_dirs
    load.ensure_dirs()
    load.ensure_dirs()  # idempotent
    assert raw.is_dir() and processed.is_dir()


def test_have_kaggle_creds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    json_path, token_path = tmp_path / "kaggle.json", tmp_path / "access_token"
    monkeypatch.setattr(load, "KAGGLE_JSON", json_path)
    monkeypatch.setattr(load, "KAGGLE_TOKEN", token_path)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    assert load.have_kaggle_creds() is False

    # Half of the env pair is not enough.
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    assert load.have_kaggle_creds() is False

    monkeypatch.setenv("KAGGLE_KEY", "placeholder")
    assert load.have_kaggle_creds() is True
    monkeypatch.delenv("KAGGLE_USERNAME")
    monkeypatch.delenv("KAGGLE_KEY")

    json_path.write_text("{}")
    assert load.have_kaggle_creds() is True
    json_path.unlink()

    token_path.write_text("x")
    assert load.have_kaggle_creds() is True


def test_build_url_dataset_corrects_polarity_and_cleans(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "phiusiil.csv"
    pd.DataFrame(
        {
            "URL": [
                "https://legit.example.org/",  # raw 1 -> legitimate
                "http://phish.example.tk/login",  # raw 0 -> phishing
                "http://phish.example.tk/login",  # duplicate url
                "https://weird.example.net/",  # unknown label
            ],
            "label": ["1", "0", "0", "maybe"],
            "Extra": [1, 2, 3, 4],
        }
    ).to_csv(csv, index=False)

    df = load.build_url_dataset(csv)

    assert list(df.columns) == ["url", "is_phish"]
    by_url = dict(zip(df["url"], df["is_phish"], strict=True))
    assert by_url == {"https://legit.example.org/": 0, "http://phish.example.tk/login": 1}
    assert "phish=1  benign=1" in capsys.readouterr().out


def test_build_url_dataset_is_deterministic_and_shuffled(tmp_path: Path) -> None:
    csv = tmp_path / "phiusiil.csv"
    _phiusiil_csv(csv)
    first = load.build_url_dataset(csv)
    second = load.build_url_dataset(csv)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 120
    # Source order is all-legit then all-phish; a shuffle must interleave them.
    assert first["is_phish"].iloc[:60].nunique() == 2


def test_build_url_dataset_accepts_alternate_column_names(tmp_path: Path) -> None:
    csv = tmp_path / "other.csv"
    pd.DataFrame({"Domain": ["a.example.com", "b.example.com"], "type": [1, 0]}).to_csv(
        csv, index=False
    )
    df = load.build_url_dataset(csv)
    assert dict(zip(df["url"], df["is_phish"], strict=True)) == {
        "a.example.com": 0,
        "b.example.com": 1,
    }


def test_build_tranco_probe_is_benign_only_and_limited(tmp_path: Path) -> None:
    csv = tmp_path / "tranco.csv"
    _tranco_csv(csv, n=30)
    probe = load.build_tranco_probe(csv, n=10)
    assert list(probe.columns) == ["url", "is_phish"]
    assert len(probe) == 10
    assert (probe["is_phish"] == 0).all()
    assert probe["url"].iloc[0] == "https://top0.com"
    assert probe["url"].str.startswith("https://").all()


def test_split_and_save_stratifies_and_keeps_splits_disjoint(
    data_dirs: tuple[Path, Path],
) -> None:
    _, processed = data_dirs
    processed.mkdir(parents=True)
    csv = processed.parent / "phiusiil.csv"
    _phiusiil_csv(csv)
    tranco_csv = processed.parent / "tranco.csv"
    _tranco_csv(tranco_csv)
    df = load.build_url_dataset(csv)
    probe = load.build_tranco_probe(tranco_csv)

    load.split_and_save(df, probe)

    train = pd.read_parquet(processed / "url_train.parquet")
    val = pd.read_parquet(processed / "url_val.parquet")
    test = pd.read_parquet(processed / "url_test.parquet")
    saved_probe = pd.read_parquet(processed / "url_probe_tranco.parquet")

    assert (len(train), len(val), len(test)) == (96, 12, 12)
    for split in (train, val, test):
        assert split["is_phish"].mean() == pytest.approx(0.5)
    urls = [set(s["url"]) for s in (train, val, test)]
    assert not (urls[0] & urls[1]) and not (urls[0] & urls[2]) and not (urls[1] & urls[2])
    assert urls[0] | urls[1] | urls[2] == set(df["url"])
    # The Tranco probe stays held out: saved apart, absent from every training split.
    assert set(saved_probe["url"]).isdisjoint(urls[0] | urls[1] | urls[2])
    assert len(saved_probe) == len(probe)


def test_download_phiusiil_runs_kaggle_cli_and_returns_csv(
    data_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, _ = data_dirs
    raw.mkdir(parents=True)
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        assert check is True
        (raw / "phiusiil" / "data.csv").write_text("URL,label\n")

    monkeypatch.setattr(subprocess, "run", fake_run)

    path = load.download_phiusiil()

    assert path == raw / "phiusiil" / "data.csv"
    assert calls[0][:4] == ["kaggle", "datasets", "download", "-d"]
    assert load.PHIUSIIL_DATASET in calls[0]


def test_download_tranco_reuses_existing_file_without_network(
    data_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, _ = data_dirs
    raw.mkdir(parents=True)
    existing = raw / "tranco_top1m.csv"
    existing.write_text("1,example.com\n")

    import httpx

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not download when the file exists")

    monkeypatch.setattr(httpx, "Client", no_network)

    assert load.download_tranco() == existing


def test_main_offline_builds_all_splits(
    data_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, processed = data_dirs
    (raw / "phiusiil").mkdir(parents=True)
    _phiusiil_csv(raw / "phiusiil" / "data.csv")
    _tranco_csv(raw / "tranco_top1m.csv")
    monkeypatch.setattr(sys, "argv", ["load"])

    load.main()

    for name in ("url_train", "url_val", "url_test", "url_probe_tranco"):
        assert (processed / f"{name}.parquet").exists()


def test_main_download_without_credentials_exits_before_any_download(
    data_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["load", "--download"])
    monkeypatch.setattr(load, "have_kaggle_creds", lambda: False)

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("download attempted without credentials")

    monkeypatch.setattr(load, "download_phiusiil", boom)
    monkeypatch.setattr(load, "download_tranco", boom)

    with pytest.raises(SystemExit, match="Kaggle credentials"):
        load.main()

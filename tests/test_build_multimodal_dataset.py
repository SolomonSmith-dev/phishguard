"""HTML and screenshot split building from scraped snapshots.

These splits feed the DistilBERT and EfficientNet trainers. A URL that lands in
two splits, or a screenshot filed under the wrong label folder, would quietly
inflate or corrupt every multi-modal metric, so both are tested explicitly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from phishguard.data import build_multimodal_dataset as bmd


def _snapshot_rows(tmp_path: Path, n_each: int, with_png: bool = True) -> pd.DataFrame:
    """n_each phish and n_each benign scraped rows with real files on disk."""
    html_dir, img_dir = tmp_path / "html", tmp_path / "img"
    html_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in (0, 1):
        for i in range(n_each):
            stem = f"{'p' if label else 'b'}{i}"
            html_path = html_dir / f"{stem}.html"
            html_path.write_text(f"<html>{stem}</html>", encoding="utf-8")
            shot = img_dir / f"{stem}.png"
            if with_png:
                shot.write_bytes(b"\x89PNG-" + stem.encode())
            rows.append(
                {
                    "url": f"https://{stem}.example.com/",
                    "ok": True,
                    "html_path": str(html_path),
                    "screenshot_path": str(shot),
                    "is_phish": label,
                }
            )
    return pd.DataFrame(rows)


def test_load_manifest_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text(
        json.dumps({"url": "https://a.example.com", "ok": True})
        + "\n\n   \n"
        + json.dumps({"url": "https://b.example.com", "ok": False})
        + "\n"
    )
    df = bmd.load_manifest(path)
    assert df["url"].tolist() == ["https://a.example.com", "https://b.example.com"]
    assert df["ok"].tolist() == [True, False]


def test_join_with_labels_keeps_only_labelled_successful_scrapes() -> None:
    manifest = pd.DataFrame(
        {
            "url": ["https://a", "https://b", "https://c", "https://unlabelled"],
            "ok": [True, False, True, True],
        }
    )
    labels = pd.DataFrame(
        {"url": ["https://a", "https://b", "https://c"], "is_phish": [1, 0, 0], "other": 9}
    )

    out = bmd.join_with_labels(manifest, labels)

    assert out["url"].tolist() == ["https://a", "https://c"]  # b failed, unlabelled has no label
    assert out["is_phish"].tolist() == [1, 0]
    assert out.index.tolist() == [0, 1]
    assert "other" not in out.columns


def test_write_html_splits_partitions_without_overlap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    df = _snapshot_rows(tmp_path, n_each=20)
    out = tmp_path / "out"

    bmd.write_html_splits(df, out)

    train = pd.read_parquet(out / "html_train.parquet")
    val = pd.read_parquet(out / "html_val.parquet")
    test = pd.read_parquet(out / "html_test.parquet")
    assert (len(train), len(val), len(test)) == (28, 6, 6)
    sets = [set(s["url"]) for s in (train, val, test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert sets[0] | sets[1] | sets[2] == set(df["url"])
    for split in (train, val, test):
        assert split["is_phish"].nunique() == 2
        assert list(split.columns) == ["url", "html_text", "is_phish"]
    row = train.iloc[0]
    assert row["html_text"] == f"<html>{row['url'].split('//')[1].split('.')[0]}</html>"
    assert "html  train=28 val=6 test=6" in capsys.readouterr().out


def test_write_html_splits_is_reproducible_for_a_seed(tmp_path: Path) -> None:
    df = _snapshot_rows(tmp_path, n_each=20)
    bmd.write_html_splits(df, tmp_path / "a", seed=5)
    bmd.write_html_splits(df, tmp_path / "b", seed=5)
    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp_path / "a" / f"html_{name}.parquet"),
            pd.read_parquet(tmp_path / "b" / f"html_{name}.parquet"),
        )


def test_write_html_splits_tolerates_bad_bytes_and_missing_files(tmp_path: Path) -> None:
    df = _snapshot_rows(tmp_path, n_each=10)
    Path(df.loc[0, "html_path"]).write_bytes(b"<html>caf\xe9 \xff</html>")  # invalid UTF-8
    Path(df.loc[1, "html_path"]).unlink()  # scrape row points at a file that is gone
    out = tmp_path / "out"

    bmd.write_html_splits(df, out)

    kept = pd.concat(pd.read_parquet(out / f"html_{n}.parquet") for n in ("train", "val", "test"))
    assert len(kept) == len(df) - 1
    assert df.loc[1, "url"] not in set(kept["url"])
    assert "caf" in kept.loc[kept["url"] == df.loc[0, "url"], "html_text"].iloc[0]


def test_write_html_splits_small_or_single_class_input_goes_to_train_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    df = _snapshot_rows(tmp_path, n_each=2)  # 4 rows: too few to stratify
    out = tmp_path / "out"

    bmd.write_html_splits(df, out)

    assert len(pd.read_parquet(out / "html_train.parquet")) == 4
    assert not (out / "html_val.parquet").exists()
    assert not (out / "html_test.parquet").exists()
    assert "train-only" in capsys.readouterr().out

    single = _snapshot_rows(tmp_path / "s", n_each=10).query("is_phish == 1")
    out2 = tmp_path / "out2"
    bmd.write_html_splits(single, out2)
    assert (out2 / "html_train.parquet").exists()
    assert not (out2 / "html_val.parquet").exists()


def test_write_html_splits_with_nothing_readable_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    df = _snapshot_rows(tmp_path, n_each=3)
    df["html_path"] = str(tmp_path / "gone.html")
    out = tmp_path / "out"

    bmd.write_html_splits(df, out)

    assert not out.exists()
    assert "no html rows" in capsys.readouterr().out


def _png_names(split_dir: Path) -> dict[str, set[str]]:
    return {label: {p.name for p in (split_dir / label).glob("*.png")} for label in ("benign", "phish")}


def test_write_image_splits_files_each_screenshot_under_its_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    df = _snapshot_rows(tmp_path, n_each=20)
    out = tmp_path / "shots"

    bmd.write_image_splits(df, out)

    seen: set[str] = set()
    counts = {}
    for split in ("train", "val", "test"):
        names = _png_names(out / split)
        counts[split] = sum(len(v) for v in names.values())
        # file stems encode the true label: p* is phish, b* is benign
        assert all(n.startswith("p") for n in names["phish"])
        assert all(n.startswith("b") for n in names["benign"])
        assert names["phish"] and names["benign"]
        all_names = names["phish"] | names["benign"]
        assert seen.isdisjoint(all_names), "a screenshot landed in two splits"
        seen |= all_names
    assert counts == {"train": 28, "val": 6, "test": 6}
    assert len(seen) == 40
    assert "img   train=28 val=6 test=6" in capsys.readouterr().out


def test_write_image_splits_copies_file_contents(tmp_path: Path) -> None:
    df = _snapshot_rows(tmp_path, n_each=20)
    out = tmp_path / "shots"
    bmd.write_image_splits(df, out)
    copied = next((out / "train" / "phish").glob("*.png"))
    assert copied.read_bytes() == b"\x89PNG-" + copied.stem.encode()


def test_write_image_splits_skips_rows_without_a_screenshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    df = _snapshot_rows(tmp_path, n_each=3)
    df["screenshot_path"] = None
    out = tmp_path / "shots"

    bmd.write_image_splits(df, out)

    assert not out.exists()
    assert "no screenshots" in capsys.readouterr().out


def test_write_image_splits_small_input_all_goes_to_train(tmp_path: Path) -> None:
    df = _snapshot_rows(tmp_path, n_each=2)
    out = tmp_path / "shots"

    bmd.write_image_splits(df, out)

    assert sum(len(v) for v in _png_names(out / "train").values()) == 4
    assert sum(len(v) for v in _png_names(out / "val").values()) == 0
    assert sum(len(v) for v in _png_names(out / "test").values()) == 0
    # All class folders exist so an ImageFolder loader does not fail on empty splits.
    for split in ("train", "val", "test"):
        assert (out / split / "phish").is_dir() and (out / split / "benign").is_dir()


def test_write_image_splits_ignores_screenshots_missing_on_disk(tmp_path: Path) -> None:
    df = _snapshot_rows(tmp_path, n_each=20)
    Path(df.loc[0, "screenshot_path"]).unlink()
    out = tmp_path / "shots"

    bmd.write_image_splits(df, out)

    total = sum(len(v) for s in ("train", "val", "test") for v in _png_names(out / s).values())
    assert total == 39


def test_main_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df = _snapshot_rows(tmp_path, n_each=20)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps({k: r[k] for k in ("url", "ok", "html_path", "screenshot_path")})
            for _, r in df.iterrows()
        )
        + "\n"
    )
    labels = tmp_path / "labels.parquet"
    df[["url", "is_phish"]].to_parquet(labels, index=False)
    out_html, out_img = tmp_path / "html_out", tmp_path / "img_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bmd",
            "--manifest", str(manifest),
            "--labels", str(labels),
            "--output-html", str(out_html),
            "--output-img", str(out_img),
        ],
    )  # fmt: skip

    bmd.main()

    assert (out_html / "html_train.parquet").exists()
    assert (out_html / "html_val.parquet").exists()
    assert (out_html / "html_test.parquet").exists()
    assert len(list(out_img.rglob("*.png"))) == 40

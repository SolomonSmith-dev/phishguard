"""The README first screen quotes the latest honest ONNX report verbatim.

The first screen is the README text before the first ``##`` heading. AUC,
false-positive rate, threshold, and set sizes there have to be the figures
in that report, not a rounded or leaky-split number.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
README = ROOT / "README.md"

_TEST_HEADING = "Test split, served path (ONNX session + isotonic calibrator in Python)"
_PROBE_HEADING = "Tranco top-5000 probe, served path (benign-only, FPR-style)"


def _is_honest_onnx_report(path: Path) -> bool:
    if "LEAKY" in path.name.upper():
        return False
    text = path.read_text(encoding="utf-8")
    return re.search(r"LEAKY", text, flags=re.I) is None


def _latest_honest_onnx_report() -> Path:
    candidates = [path for path in REPORTS.glob("url_onnx_*.md") if _is_honest_onnx_report(path)]
    assert candidates, "no honest reports/url_onnx_*.md artifact"
    return max(candidates, key=lambda path: path.name)


def _token_re(token: str) -> re.Pattern[str]:
    """Match a whole number. A sentence period may follow it.

    ``0.9942`` matches ``0.9942.`` and does not match ``0.99429`` or ``0.9942.9``.
    """
    return re.compile(rf"(?<![\d.]){re.escape(token)}(?!\d|\.\d|[eE][+-]?\d)")


def _has_token(text: str, token: str) -> bool:
    return _token_re(token).search(text) is not None


def _n_equals_re(count: str) -> re.Pattern[str]:
    """Match ``n=<count>`` only, so top-5000 does not satisfy n=5000."""
    return re.compile(rf"(?<![\w.])n={re.escape(count)}(?!\d)")


def _has_n_equals(text: str, count: str) -> bool:
    return _n_equals_re(count).search(text) is not None


def _source_link_re(name: str) -> re.Pattern[str]:
    """A real Markdown link: opening bracket, label, and reports/ target."""
    filename = re.escape(name)
    return re.compile(rf"\[`reports/{filename}`\]\(reports/{filename}\)")


def _token_near_n(text: str, token: str, count: str, window: int) -> bool:
    for match in _token_re(token).finditer(text):
        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        if _n_equals_re(count).search(text[start:end]):
            return True
    return False


def _tokens_within(text: str, left: str, right: str, window: int) -> bool:
    for match in _token_re(left).finditer(text):
        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        if _token_re(right).search(text[start:end]):
            return True
    return False


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^## {re.escape(heading)}\s*$", text, flags=re.M)
    assert match is not None, f"missing heading: {heading}"
    rest = text[match.end() :]
    nxt = re.search(r"^## ", rest, flags=re.M)
    return rest[: nxt.start()] if nxt else rest


def _table_value(section: str, metric: str) -> str:
    match = re.search(
        rf"^\|\s*{re.escape(metric)}\s*\|\s*([^|]+?)\s*\|",
        section,
        flags=re.M,
    )
    assert match is not None, f"missing metric {metric}"
    return match.group(1)


def _first_screen(readme: str) -> str:
    return readme.partition("\n## ")[0]


def test_readme_first_screen_quotes_latest_honest_onnx_report() -> None:
    report = _latest_honest_onnx_report()
    body = report.read_text(encoding="utf-8")
    test_section = _section(body, _TEST_HEADING)
    probe_section = _section(body, _PROBE_HEADING)
    auc = _table_value(test_section, "auc")
    fpr = _table_value(probe_section, "fpr_at_0.7")
    probe_n = _table_value(probe_section, "n")
    test_n_match = re.search(r"^n=(\d+)\s*$", test_section, flags=re.M)
    assert test_n_match is not None, "served test split has no n=<count> line"
    test_n = test_n_match.group(1)

    first = _first_screen(README.read_text(encoding="utf-8"))
    problems: list[str] = []
    if "LEAKY" in first.upper():
        problems.append("first screen cites a LEAKY artifact")
    if not _is_honest_onnx_report(report):
        problems.append(f"{report.name} is not an honest report")
    cited = sorted(set(re.findall(r"url_onnx_\d{4}-\d{2}-\d{2}\.md", first)))
    if cited != [report.name]:
        problems.append(f"cited onnx reports {cited}, want only {report.name}")
    if _source_link_re(report.name).search(first) is None:
        problems.append(f"missing markdown link to reports/{report.name}")
    if "test split" not in first:
        problems.append("test split label missing")
    probe_label = rf"Tranco top-{re.escape(probe_n)}(?!\d)"
    if re.search(probe_label, first) is None:
        problems.append(f"Tranco top-{probe_n} label missing")
    if re.search(r"benign-only(?![\w-])", first) is None:
        problems.append("benign-only label missing")
    if re.search(r"threshold 0\.7(?!\d|\.\d|[eE][+-]?\d)", first) is None:
        problems.append("threshold 0.7 phrase missing")
    for label, token in (
        ("auc", auc),
        ("fpr_at_0.7", fpr),
    ):
        if not _has_token(first, token):
            problems.append(f"{label} {token} missing as a whole number")
    if not _has_n_equals(first, test_n):
        problems.append(f"test n={test_n} missing")
    if not _has_n_equals(first, probe_n):
        problems.append(f"probe n={probe_n} missing")
    if not _token_near_n(first, auc, test_n, 80):
        problems.append(f"auc {auc} is not next to n={test_n}")
    if not _token_near_n(first, fpr, probe_n, 120):
        problems.append(f"fpr {fpr} is not next to n={probe_n}")
    if not _tokens_within(first, fpr, "0.7", 80):
        problems.append(f"fpr {fpr} is not next to threshold 0.7")
    assert not problems, "; ".join(problems)


def test_number_token_does_not_match_a_longer_number() -> None:
    assert _has_token("AUC 0.9942.", "0.9942")
    assert not _has_token("AUC 0.99429.", "0.9942")
    assert not _has_token("AUC 0.9942.9", "0.9942")
    assert not _has_token("FPR 0.01549.", "0.0154")
    assert not _has_token("threshold 0.75", "0.7")
    assert not _has_token("n=235370", "23537")
    assert _has_token("Tranco top-5000", "5000")
    assert not _has_token("Tranco top-50000", "5000")
    assert not _has_token("AUC 0.9942e-1", "0.9942")
    assert _has_n_equals("probe (n=5000).", "5000")
    assert not _has_n_equals("Tranco top-5000 (n=50000)", "5000")
    name = "url_onnx_2026-11-16.md"
    good = f"[`reports/{name}`](reports/{name})"
    broken = f"`reports/{name}`](reports/{name})"
    assert _source_link_re(name).search(good)
    assert _source_link_re(name).search(broken) is None

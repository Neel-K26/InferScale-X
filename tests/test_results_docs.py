"""The published results: docs/mi300x_results.md must be what the generator builds from docs/results/,
and nothing under docs/results/ may carry host names, public IP addresses, device identifiers or secrets."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "results"))
import make_results  # noqa: E402

PUBLISHED = [make_results.DOC, *sorted(p for p in make_results.OUT.rglob("*") if p.is_file())]


def test_results_doc_is_generated_from_the_committed_files():
    assert make_results.DOC.read_text() == make_results.build_doc()  # also runs the generator's own checks


def test_published_files_carry_no_identifiers_or_secrets():
    forbidden = {
        "non-loopback IPv4": r"\b(?!127\.|0\.0\.0\.0)(\d{1,3}\.){3}\d{1,3}\b",
        "UUID": r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
        "host name field": r'(?m)^# host:|^host=|"host":|devcloud',
        "device serial or bus id": r"ASIC_SERIAL|\bBDF\b|\bUUID\b|KFD_ID|\bGUID\b",
        "credential": r"(?i)password|secret|api[_-]?key|BEGIN [A-Z ]*PRIVATE KEY|ssh-(rsa|ed25519)|\bhf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}",
        "e-mail address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    }
    for path in PUBLISHED:
        text = path.read_text()
        for what, pattern in forbidden.items():
            assert not re.search(pattern, text), f"{what} in {path.relative_to(ROOT)}: {re.search(pattern, text).group()!r}"


def test_cleaning_removes_what_it_should():
    dirty = "# host: 0\nhost=abc\nip 203.0.113.7 local 127.0.0.1\nid 00000000-0000-0000-0000-000000000000\nkeep\n"
    assert make_results.clean(dirty) == "ip [ip removed] local 127.0.0.1\nid [id removed]\nkeep\n"


def test_each_table_in_the_doc_holds_only_its_own_rows():
    parts = make_results.DOC.read_text().split("\n## ")
    part = {p.split(":")[0]: p for p in parts}
    data = lambda text: [l for l in text.splitlines() if l.startswith("|") and not l.startswith("|---")][1:]  # without header
    assert [r.split("|")[1].strip() for r in data(part["C2"])] == ["baseline"] * 4
    assert [r.split("|")[2].strip() for r in data(part["C2"])] == ["1", "4", "16", "64"]
    c4 = part["C4"].split("**Weak at high")[0]
    assert len(data(c4)) == 16 and all(r.count("|") == 10 for r in c4.splitlines() if r.startswith("|"))
    backend = part["C3"].split("Backend selected in each launch:")[1]
    assert all(l.count("|") == 3 for l in backend.splitlines() if l.startswith("|")) and len(data(backend)) == 5
    assert len(data(part["C5"])) == 2

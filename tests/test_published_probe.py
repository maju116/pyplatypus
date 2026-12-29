"""The parsing and the controls of `tools/check_published.py`. `pyplatypus#492`.

The probe asks PyPI, so its network half cannot be tested here and is not simulated. What
can be tested is everything that decides what an answer MEANS: the two parsers, the two
controls, and the rule that absence needs agreement while presence does not.

`test_a_version_is_not_a_substring_of_another_version` is the one that matters. The existing
`measurements/release/index_probe.sh` asks with `grep -c`, which is right for confirming a
release and wrong for reporting absence: `0.8.0a1` occurs inside `0.8.0a19`, so a missing
version reads as present. That is the comfortable direction, and a check that is wrong that
way is green and useless at once.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import check_published as probe

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _html(filenames: list[str]) -> str:
    """A simple-index page in the shape PyPI serves, which is what the parser is written for."""
    links = "\n".join(
        f'    <a href="https://files.example/{n}#sha256=x">{n}</a><br/>' for n in filenames
    )
    return f"<!DOCTYPE html><html><body><h1>Links</h1>\n{links}\n</body></html>"


def _json(versions: list[str], filenames: list[str]) -> str:
    return json.dumps(
        {
            "meta": {"api-version": "1.4"},
            "name": "pyplatypus",
            "versions": versions,
            "files": [{"filename": n, "url": f"https://files.example/{n}"} for n in filenames],
        }
    )


FILES = [
    "pyplatypus-0.8.0a1-py3-none-any.whl",
    "pyplatypus-0.8.0a1.tar.gz",
    "pyplatypus-0.8.0a19-py3-none-any.whl",
    "pyplatypus-0.8.0a19.tar.gz",
]


def test_a_version_is_not_a_substring_of_another_version():
    """The decisive case, and the reason this does not use `grep -c`.

    A listing that holds `0.8.0a19` and not `0.8.0a1` must report `0.8.0a1` ABSENT. A
    substring match reports it present, which is a missing release reading as published.
    """
    only_19 = [n for n in FILES if "0.8.0a19" in n]
    page = _html(only_19)
    assert "0.8.0a1" in page, "the substring really is in the page, which is the whole trap"
    assert probe.versions_from_html(page) == {"0.8.0a19"}
    assert "0.8.0a1" not in probe.versions_from_html(page)
    assert "0.8.0a1" not in probe.versions_from_json(_json(["0.8.0a19"], only_19))


def test_the_two_representations_agree_on_one_file_set():
    """A §3F pair in miniature: two ways of naming the same versions, held to each other.

    The HTML has no `versions` field, so its half is built from filenames while the JSON's
    is the index saying so itself. If those ever disagree the probe is comparing two
    different questions, which is the failure that row of §3F was written about.
    """
    assert (
        probe.versions_from_html(_html(FILES))
        == probe.versions_from_json(_json(["0.8.0a1", "0.8.0a19"], FILES))
        == {"0.8.0a1", "0.8.0a19"}
    )


def test_both_filename_shapes_are_read():
    """A wheel carries build tags after the version and an sdist carries none, so the two
    need different arithmetic and a parser that handles one silently halves the listing."""
    assert probe.versions_from_html(_html(["pyplatypus-0.8.0a87-py3-none-any.whl"])) == {"0.8.0a87"}
    assert probe.versions_from_html(_html(["pyplatypus-0.8.0a87.tar.gz"])) == {"0.8.0a87"}


def test_the_json_half_refuses_a_payload_without_pep_700_versions():
    """Inferring versions from filenames on BOTH sides would make the pair above one
    question asked twice rather than two instruments."""
    payload = json.dumps({"meta": {"api-version": "1.0"}, "name": "pyplatypus", "files": []})
    with pytest.raises(SystemExit, match="no `versions` key"):
        probe.versions_from_json(payload)


def test_a_short_listing_refuses_as_the_instrument_rather_than_as_a_verdict():
    """§4: an empty page, an error body and a parser that stopped matching all read exactly
    like a project with nothing published, and none of them is a reading."""
    with pytest.raises(SystemExit, match="under the floor"):
        probe.check_the_instrument(1, {"html": {"0.8.0a87"}, "json": {"0.8.0a87"}})


def test_the_control_version_being_present_refuses():
    """If `0.8.0a99` ever reads as published the probe cannot report absence at all, so its
    verdict about any version means nothing."""
    listing = {str(n) for n in range(probe.VERSION_FLOOR + 1)} | {probe.CONTROL_VERSION}
    with pytest.raises(SystemExit, match="cannot report absence"):
        probe.check_the_instrument(1, {"html": listing, "json": listing})


def test_the_controls_pass_on_a_healthy_listing():
    """The positive control for the two refusals above: a listing that is fine raises nothing."""
    listing = {f"0.8.0a{n}" for n in range(probe.VERSION_FLOOR + 5)}
    assert probe.check_the_instrument(1, {"html": listing, "json": listing}) is None


def test_present_everywhere_is_green():
    rounds = [{"html": {"0.8.0a87"}, "json": {"0.8.0a87"}}] * 2
    code, sentence = probe.verdict("0.8.0a87", rounds)
    assert code == 0 and "is on PyPI" in sentence


def test_absent_everywhere_is_the_one_thing_this_reports():
    rounds = [{"html": {"0.8.0a86"}, "json": {"0.8.0a86"}}] * 2
    code, sentence = probe.verdict("0.8.0a87", rounds)
    assert code == 1
    assert "PyPI does not have it" in sentence


def test_a_disagreement_is_reported_as_lag_rather_than_as_news():
    """§3B.9 measured the two representations contradicting each other in both directions for
    minutes after a release. A version published just now reads like this, and refusing on
    it would make the check cry wolf on every release it is meant to confirm."""
    rounds = [
        {"html": {"0.8.0a87"}, "json": set()},
        {"html": {"0.8.0a87"}, "json": {"0.8.0a87"}},
    ]
    code, sentence = probe.verdict("0.8.0a87", rounds)
    assert code == 0
    assert "lag rather than news" in sentence


def test_absence_needs_every_round_and_not_just_the_last():
    """One round seeing it is enough for the version to exist: a thing cannot be unpublished
    by a later read, and §3B.9 records this index going BACKWARDS between two reads."""
    rounds = [
        {"html": {"0.8.0a87"}, "json": {"0.8.0a87"}},
        {"html": set(), "json": set()},
    ]
    code, _ = probe.verdict("0.8.0a87", rounds)
    assert code == 0


def test_the_version_is_read_from_this_repository_rather_than_only_a_fixture():
    """The half a fixture cannot prove: that the probe reads the field which actually
    decides what gets published, in the file as it stands."""
    import pyplatypus

    assert probe.declared_version(ROOT) == pyplatypus.__version__

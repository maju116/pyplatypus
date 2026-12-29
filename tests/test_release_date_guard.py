"""The calibration of `tools/check_release_date.py`, at both ends. `pyplatypus#491`.

The guard runs once per release, in `publish.yml`, where nothing can test it. What can be
tested is the only part that is a judgement rather than a reading: which day an instant
belongs to, and therefore which releases it refuses.

Every instant below is real, read off the tag object, and every claimed date is what that
tag's own tree actually carried - except `a54`'s and `a87`'s, which are the states those two
releases were in before §3B.7's manual clock read caught them. Measured over all 87 readable
tags, three releases had **both** fields wrong at once, which is the class the existing date
test cannot see because it holds the two fields to each other:

    a19   cut 2026-10-13 07:37 CEST   cff 10-11, changelog 10-12   SHIPPED
    a26   cut 2026-10-16 07:33 CEST   both 10-15                   SHIPPED
    a42   cut 2026-10-26 00:02 CET    both 10-25                   correct - see below

`a42` is why there are two frames rather than one. It was tagged two minutes past local
midnight and dated the day before, which is the tag's day in UTC; a rule comparing in the
author's zone alone refuses it, and it is a correct release.

`a26` is why there is no tolerance. It is one day early, it shipped, and its tag was cut at
07:33 - where both frames give the same day. A `<= 1 day` bound passes it.

Those two ends are the same size, so no number separates them and the separation is the
midnight window instead. `test_the_two_frames_are_doing_the_work` and
`test_a_one_day_bound_would_have_passed_a_release_that_shipped_wrong` are the controls that
it is the window doing it rather than the arithmetic happening to agree.
"""

from __future__ import annotations

import datetime
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import check_release_date as guard

ROOT = pathlib.Path(__file__).resolve().parents[1]

A19_TAGGED = "2026-10-13T07:37:11+02:00"
A26_TAGGED = "2026-10-16T07:33:38+02:00"
A42_TAGGED = "2026-10-26T00:02:16+01:00"
A54_TAGGED = "2026-10-29T09:37:04+01:00"
A87_TAGGED = "2026-12-29T12:10:28+01:00"


def _both(day: str) -> dict[str, datetime.date]:
    """Both fields claiming one date, which is how this has always looked.

    `a26`, `a42`, `a54` and `a87` were each wrong - or right - in both fields at once,
    because the two are written by hand in one sitting and the existing test holds them to
    each other. `a19` is the exception and has its own case below.
    """
    return {
        "CITATION.cff": datetime.date.fromisoformat(day),
        "CHANGELOG.md": datetime.date.fromisoformat(day),
    }


def test_a19_shipped_with_both_fields_wrong_and_is_refused():
    """Two days out in one field and one in the other, and nothing could see it."""
    claimed = {
        "CITATION.cff": datetime.date(2026, 10, 11),
        "CHANGELOG.md": datetime.date(2026, 10, 12),
    }
    wrong = guard.complaints(claimed, guard.tag_days(A19_TAGGED))
    assert len(wrong) == 2, wrong
    assert any("-2 days" in s for s in wrong) and any("-1 days" in s for s in wrong), wrong


def test_a26_shipped_one_day_early_and_is_refused_which_is_the_tight_end():
    """The narrowest defect that has actually reached PyPI, and the reason for no tolerance.

    Its tag was cut at 07:33, so both frames give 2026-10-16 and there is no midnight window
    to hide in. This is the assertion a one-day bound fails.
    """
    days = guard.tag_days(A26_TAGGED)
    assert len(set(days.values())) == 1, ("a morning tag must give one day in both frames", days)
    wrong = guard.complaints(_both("2026-10-15"), days)
    assert len(wrong) == 2, wrong
    assert all("-1 days" in s for s in wrong), wrong


def test_a42_was_tagged_past_local_midnight_and_is_accepted_which_is_the_loose_end():
    """A correct release, dated the day the work was done, tagged 00:02:16 the next day.

    This is not synthetic and not a hypothetical: it is a release that went to PyPI, and the
    first version of this guard refused it.
    """
    days = guard.tag_days(A42_TAGGED)
    assert set(days.values()) == {datetime.date(2026, 10, 25), datetime.date(2026, 10, 26)}, days
    assert guard.complaints(_both("2026-10-25"), days) == []
    # and the other side of that window is a legitimate thing to write too
    assert guard.complaints(_both("2026-10-26"), days) == []


def test_the_two_frames_are_doing_the_work():
    """The control for the case above: either frame alone gets one of the two rows wrong.

    Without this, `test_a42_...` passes whether or not both frames are consulted - §4's *a
    test that restates the value it is checking is checking itself*, one level up.
    """
    local_only = {"Europe/Warsaw": guard.tag_days(A42_TAGGED)["Europe/Warsaw"]}
    assert guard.complaints(_both("2026-10-25"), local_only) != [], (
        "the author's zone alone refuses a42, which is the defect this guard was rewritten for"
    )
    utc_only = {"UTC": guard.tag_days(A42_TAGGED)["UTC"]}
    assert guard.complaints(_both("2026-10-26"), utc_only) != [], (
        "UTC alone refuses the other legitimate reading of the same midnight tag"
    )


def test_a_one_day_bound_would_have_passed_a_release_that_shipped_wrong():
    """The control that this is a window rather than a tolerance.

    Stated as arithmetic rather than as prose so it cannot quietly stop being true: a26's
    claimed date is exactly one day from the only day its tag was cut on, so any bound that
    admits one day admits it.
    """
    day = min(guard.tag_days(A26_TAGGED).values())
    assert (datetime.date(2026, 10, 15) - day).days == -1
    assert guard.complaints(_both("2026-10-15"), guard.tag_days(A26_TAGGED)) != []


@pytest.mark.parametrize(
    ("tagged", "claimed", "gap"),
    [
        (A54_TAGGED, "2026-10-28", "-1 days"),
        (A87_TAGGED, "2026-12-14", "-15 days"),
    ],
)
def test_the_two_near_misses_are_refused(tagged, claimed, gap):
    """What §3B.7's manual clock read caught before the tag, at one day and at fifteen.

    Neither reached PyPI, so these are the step working rather than the defect shipping -
    and the whole of `#491` is that the step is exactly as reliable as remembering it.
    """
    wrong = guard.complaints(_both(claimed), guard.tag_days(tagged))
    assert len(wrong) == 2, wrong
    assert all(gap in s for s in wrong), wrong


def test_the_releases_as_they_actually_went_out_pass():
    """The positive control for the whole file, over every row whose tree was correct."""
    assert guard.complaints(_both("2026-12-29"), guard.tag_days(A87_TAGGED)) == []
    assert guard.complaints(_both("2026-10-29"), guard.tag_days(A54_TAGGED)) == []
    assert guard.complaints(_both("2026-10-25"), guard.tag_days(A42_TAGGED)) == []


def test_one_field_wrong_is_named_on_its_own():
    """The existing suite holds the two fields to each other, so this cannot reach a release
    - but the guard must not report it as both, or the message sends somebody to re-read a
    file that is right."""
    claimed = {
        "CITATION.cff": datetime.date(2026, 12, 29),
        "CHANGELOG.md": datetime.date(2026, 12, 14),
    }
    wrong = guard.complaints(claimed, guard.tag_days(A87_TAGGED))
    assert len(wrong) == 1
    assert wrong[0].startswith("CHANGELOG.md")


@pytest.mark.parametrize(
    ("tagged", "because"),
    [
        ("", "a lightweight tag's absent tagger, once it has been through --jq"),
        ("   ", "the same, with the whitespace a shell leaves behind"),
        ("not a date", "anything that is not an instant"),
        ("2026-12-29 11:10:28", "an instant with no timezone, so its day is unknowable"),
    ],
)
def test_the_instrument_refuses_rather_than_defaulting(tagged, because):
    """§4: a guard written for an empty answer is satisfied by a non-empty error body, so the
    caller judges `gh`'s exit status and this judges the value. Neither stands in for the
    other, and an unreadable date must never become *today*."""
    with pytest.raises(SystemExit):
        guard.tag_days(tagged)


def test_a_zone_that_cannot_be_loaded_refuses_rather_than_dropping_a_frame():
    """Dropping it would leave UTC alone, which refuses one of the two readings of a
    midnight tag - the `a42` failure this guard was rewritten to avoid."""
    with pytest.raises(SystemExit, match="could not be loaded"):
        guard.tag_days(A87_TAGGED, "Mars/Olympus_Mons")


def test_a_version_with_no_dated_heading_refuses(tmp_path):
    (tmp_path / "CITATION.cff").write_text('date-released: "2026-12-29"\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("## [Unreleased]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no dated"):
        guard.claimed_days(tmp_path, "0.8.0a87")


def test_the_reader_works_against_this_repository_rather_than_only_a_fixture():
    """The calibration above is about arithmetic; reading the two fields is not.

    This is the half a fixture cannot prove - that `date-released` and the heading are where
    this module looks for them in the files as they stand - and it asserts the two agree,
    which is the existing version test's claim reached through this route. If CFF stops
    parsing as YAML, or the heading format moves, the publish step finds out here rather
    than on a tag.
    """
    import pyplatypus

    claimed = guard.claimed_days(ROOT, pyplatypus.__version__)
    assert set(claimed) == {"CITATION.cff", "CHANGELOG.md"}
    assert claimed["CITATION.cff"] == claimed["CHANGELOG.md"], claimed

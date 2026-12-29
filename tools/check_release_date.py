"""The date a release claims has to be the day its tag was cut. `pyplatypus#491`.

The suite cannot ask this. `test_the_citation_carries_the_date_the_changelog_gives_that_
version` holds `CITATION.cff`'s `date-released` and the `## [<version>]` heading **to each
other** rather than to a clock, and its own docstring states the limit: the alternative is
`date.today()`, which would fail on every day that is not release day. So two fields wrong
*together* pass every gate - §4's *a limitation written into a docstring and designed around
is a defect with an alibi*, which this repository had been paying rather than closing.

This closes it from the only place with a clock that is not the suite: the publish workflow,
which runs once, on the tag, before `pypi`. A refusal costs a re-tag; a wrong `date-released`
on PyPI costs a version number.

## What this would have caught, measured over all 87 readable tags

Not an argument from the two cases `#491` was filed on. Every tag's two fields were read out
of its own tagged tree and compared with its own `tagger.date`, and **17 disagreed**. Thirteen
are `date-released` alone, drifting while the changelog heading was right - the drift the
existing test was written for and now prevents. The ones that matter here are the three where
**both fields were wrong together**, which is the class no test can see:

    a19   cut 2026-10-13 07:37 CEST   cff 10-11 (-2)  changelog 10-12 (-1)   SHIPPED
    a26   cut 2026-10-16 07:33 CEST   both 10-15 (-1)                        SHIPPED
    a42   cut 2026-10-26 00:02 CET    both 10-25 (-1)                        see below

So the defect has reached PyPI at least twice, and `#491`'s own framing - two near-misses -
understated it. The two it names were both caught by §3B.7's manual clock read before the
tag, at 1 day (`a54`) and 15 days (`a87`), which makes that step 2 for 2 and exactly as
reliable as somebody remembering to take it.

## Which clock, and it is not the commit's

The annotated tag's own `tagger.date`, read through the API - the instrument §3B.7's
read-back already uses by hand, so this asks the question the release loop asks rather than
a neighbouring one. `github.event.head_commit.timestamp` is the commit's: `a54` was tagged
11 minutes after its commit and `a87` fifteen days after its own, so the two are not
interchangeable.

## Which day, and this is where a measurement reversed the first answer

`a42` was tagged at **00:02:16 CET, two minutes past local midnight**, and both its fields
say `2026-10-25` - the day the work was done, which is also the tag's day in **UTC** and not
in the author's zone. The first version of this tool compared in the author's zone alone, on
the reasoning that a hand-written date is a wall-clock date; that rule **refuses `a42`**,
which is a correct release, and it is the one failure mode this guard must not have.

So the tag's day is read in **both** frames and the claimed date has to be one of them:

    a19   {10-13, 10-13}  claimed 10-11 and 10-12   REFUSED   both frames agree
    a26   {10-16, 10-16}  claimed 10-15             REFUSED   both frames agree
    a42   {10-25, 10-26}  claimed 10-25             accepted  the frames disagree
    a54   {10-29, 10-29}  claimed 10-28             REFUSED   the near-miss, by hand
    a87   {12-29, 12-29}  claimed 12-14             REFUSED   the near-miss, by hand

**This is not a one-day tolerance**, and the distinction is the whole of the calibration. A
`<= 1 day` bound passes `a26`, which is a release that shipped a day early. The two frames
differ only while the offset spans midnight - one hour a day in winter, two in summer - so
the slack exists in that window and nowhere else. On `a26`'s 07:33 tag both frames give the
same day and one day early is refused.

§4 asks a bound to be calibrated against both ends with both figures written down. Here the
ends are a one-day defect that shipped and a one-day offset that is legitimate, and they are
the same size: no number separates them, so the separation is the window rather than a
number. `tests/test_release_date_guard.py` pins all five rows above.

The zone is a release-engineering fact rather than a user-facing one, so it lives here beside
its argument. If the author ever releases from another zone this refuses a correct release,
loudly, naming both readings - which is the failure this is willing to have, because the
alternative is silence in the other direction.

Run by `.github/workflows/publish.yml` under `uv run --with pyyaml --no-project`: this reads
`date-released` with `yaml.safe_load`, the same instrument the suite's own test uses, so the
two cannot disagree about that field. A second way of reading one line would be a §3F pair
with nothing holding it.
"""

from __future__ import annotations

import argparse
import datetime
import pathlib
import re
import sys
import zoneinfo

#: The author's wall clock. One of the two frames a claimed date may name; see the module
#: docstring for why there are two and why neither is a tolerance.
RELEASE_ZONE = "Europe/Warsaw"


def tag_days(tagged: str, zone: str = RELEASE_ZONE) -> dict[str, datetime.date]:
    """The calendar day a tag was cut, in both frames a hand-written date may mean.

    Refuses rather than defaulting, in each of the ways this can be handed nothing. An empty
    string is what a lightweight tag's absent tagger looks like once it has been through
    `--jq`; §4 records a guard written for an empty answer being satisfied by a non-empty
    error body, so the caller judges `gh`'s exit status and this judges the value, and
    neither stands in for the other. An unreadable date must never become *today*.

    A zone that cannot be loaded refuses too, rather than quietly leaving one frame out: the
    remaining frame would then refuse a correct release tagged near midnight, which is the
    `a42` case this tool's docstring is about, and a missing `tzdata` is one line to fix
    where a wrong verdict is a re-tag.
    """
    if not tagged or not tagged.strip():
        raise SystemExit(
            "refusing: no tagger date was read. An annotated tag carries one; a lightweight "
            "tag carries none, and nothing else about it says so"
        )
    try:
        instant = datetime.datetime.fromisoformat(tagged.strip())
    except ValueError as error:
        raise SystemExit(f"refusing: {tagged!r} is not an ISO-8601 instant - {error}") from error
    if instant.tzinfo is None:
        raise SystemExit(
            f"refusing: {tagged!r} carries no timezone, so the day it names is unknowable. "
            "The API's `tagger.date` is offset-qualified; a value that is not did not come "
            "from there"
        )
    try:
        local = zoneinfo.ZoneInfo(zone)
    # Any failure to load the zone is the same refusal, so the clause is deliberately wide.
    except Exception as error:
        raise SystemExit(
            f"refusing: the timezone {zone!r} could not be loaded ({error}), and dropping "
            "that frame would refuse a correct release tagged near midnight"
        ) from error
    return {
        "UTC": instant.astimezone(datetime.UTC).date(),
        zone: instant.astimezone(local).date(),
    }


def _changelog_day(changelog: str, version: str) -> datetime.date:
    heading = re.search(
        rf"^## \[{re.escape(version)}\] - (\d{{4}}-\d{{2}}-\d{{2}})\s*$",
        changelog,
        re.MULTILINE,
    )
    if not heading:
        raise SystemExit(
            f"refusing: CHANGELOG.md has no dated `## [{version}]` heading. A version being "
            "released needs its own section, and `## [Unreleased]` is not one"
        )
    return datetime.date.fromisoformat(heading.group(1))


def _citation_day(citation_text: str) -> datetime.date:
    import yaml

    released = yaml.safe_load(citation_text)["date-released"]
    if isinstance(released, datetime.datetime):
        return released.date()
    if isinstance(released, datetime.date):
        return released
    return datetime.date.fromisoformat(str(released))


def claimed_days(root: pathlib.Path, version: str) -> dict[str, datetime.date]:
    """The two dates this release claims about itself, read where a reader would find them."""
    return {
        "CITATION.cff": _citation_day((root / "CITATION.cff").read_text(encoding="utf-8")),
        "CHANGELOG.md": _changelog_day(
            (root / "CHANGELOG.md").read_text(encoding="utf-8"), version
        ),
    }


def complaints(claimed: dict[str, datetime.date], days: dict[str, datetime.date]) -> list[str]:
    """Every field whose date is neither of the days the tag was cut on, as sentences.

    Returns all of them rather than the first: both fields are written by hand in one
    sitting and a release that got one wrong usually got both wrong, so naming one would
    send somebody back for a second run of this step.
    """
    acceptable = set(days.values())
    nearest = min(acceptable)
    return [
        f"{where} dates this release {day}, and the tag was cut on "
        f"{' or '.join(str(d) for d in sorted(acceptable))} ({(day - nearest).days:+d} days)"
        for where, day in sorted(claimed.items())
        if day not in acceptable
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The date a release claims, against its tag.")
    parser.add_argument("--tagged", required=True, help="the annotated tag's `tagger.date`")
    parser.add_argument("--version", required=True, help="the version being released")
    parser.add_argument("--zone", default=RELEASE_ZONE, help="the author's wall clock")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="the repository root",
    )
    arguments = parser.parse_args(argv)

    days = tag_days(arguments.tagged, arguments.zone)
    claimed = claimed_days(arguments.root, arguments.version)

    # The readings, printed whatever the verdict is: a step that only speaks when it refuses
    # cannot be told from one that did not run.
    print(f"the tag was cut at {arguments.tagged}, which is")
    for frame, day in days.items():
        print(f"  {day} in {frame}")
    if len(set(days.values())) > 1:
        print(
            "  - the two frames disagree, so this tag was cut within an hour of midnight "
            "and\n    either day is a legitimate thing for a hand-written date to say"
        )
    print("claimed:")
    for where, day in sorted(claimed.items()):
        print(f"  {where}: {day}")

    wrong = complaints(claimed, days)
    if wrong:
        print()
        for sentence in wrong:
            print(f"refusing: {sentence}")
        print(
            "\nThe dates here are written by hand and this is the only step with a clock.\n"
            "Fix them on the default branch, delete this tag and cut it again - which is\n"
            "cheap, because nothing has been published: this runs before `pypi` does."
        )
        return 1

    print("\nevery claimed date is a day this tag was cut on")
    return 0


if __name__ == "__main__":
    sys.exit(main())

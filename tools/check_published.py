"""Is the version on the default branch the one PyPI serves? `pyplatypus#492`.

`main` carried `0.8.0a87` from 2026-12-14 to 2026-12-29 while PyPI's newest was `0.8.0a86`,
and nothing in either repository said so. §1 calls that the third state a version can be in
and says it rots; the only reason it was noticed is that the author asked an unrelated
question about continuous deployment.

Measured when `#492` was filed: the gap between a release commit and its tag is a median of
about **12 minutes** over the last twelve releases, worst 69 - and those twelve minutes are
the CI run §3B.6 requires before a tag, so they are not delay. The failure is not that
tagging is manual. It is that **nothing reports the state while nobody is at the keyboard**,
and the cause of the fifteen days was an absence rather than a forgotten step.

So this is read-only: no secret, nothing irreversible, no tag and no publish. It reports.

## Which instrument, and the one thing it does NOT inherit

Both canonical representations at the canonical URL, no cache-busting parameter - a unique
URL makes the CDN fetch from origin, and then the probe answers about origin rather than
about what a resolver gets. §3B.9 records the two contradicting each other **in both
directions**, so one of them is not an answer. The third representation,
`pypi.org/pypi/<name>/json`, is deliberately not asked: it lags, and it has gone *backwards*
between two reads minutes apart, so it cannot be read at all.

`measurements/release/index_probe.sh` asks the same two with `grep -c`, which is right for
confirming a release and wrong here. A substring match cannot report absence safely:
`0.8.0a1` occurs inside `0.8.0a19`, so a version that is missing reads as present - the
comfortable direction, and the one that makes a check useless while looking green. This
compares **version strings**, out of PEP 700's `versions` on the JSON side and out of the
filenames on the HTML side.

## Why absence needs agreement and presence does not

A version the index has never had reads absent in both representations in every round. A
version published minutes ago reads absent in one and present in the other, which is the lag
§3B.9 measured. So absence is reported only when **both representations agree, in every
round**, and a disagreement is reported as a lag rather than as news. A check that cries
wolf on CDN lag is worse than no check.

## The controls, in both directions

`0.8.0a99` has to be ABSENT through the same probe, or the probe cannot report absence at
all and its verdict means nothing. And the listing has to hold at least `VERSION_FLOOR`
versions, or an empty page, an error body or a parser that stopped matching reads exactly
like a project with nothing published. Either control failing is a refusal naming the
instrument rather than a verdict about the version - §4's *when a count comes back zero,
check the instrument before believing the world*.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import tomllib
import urllib.request

INDEX = "https://pypi.org/simple/{name}/"
JSON_ACCEPT = "application/vnd.pypi.simple.v1+json"

#: A version this project will never publish, so a probe that reports it present is lying.
CONTROL_VERSION = "0.8.0a99"

#: The listing held 120 versions when this was written. A floor well under that catches an
#: empty page, an error body and a parser that has stopped matching, without going stale as
#: the project publishes more.
VERSION_FLOOR = 80

_FILENAME = re.compile(r">([^<>]+?\.(?:whl|tar\.gz))<")


def declared_version(root: pathlib.Path) -> str:
    """The version this tree would publish, read from the one file that decides it."""
    with (root / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def versions_from_json(payload: str) -> set[str]:
    """PEP 700's `versions`, which is the index saying so itself rather than us inferring."""
    document = json.loads(payload)
    if "versions" not in document:
        raise SystemExit(
            "refusing: the JSON representation carries no `versions` key. That is PEP 700 "
            "and this index has served it since api-version 1.1; without it this would be "
            "inferring versions from filenames on both sides rather than asking one of them"
        )
    return set(document["versions"])


def versions_from_html(payload: str) -> set[str]:
    """The versions the HTML listing's filenames name, parsed rather than matched.

    A wheel is `<name>-<version>-<tags>.whl` and an sdist `<name>-<version>.tar.gz`, so the
    version is what sits between the first hyphen and the next structural separator. Built
    from the filenames because the HTML representation has no `versions` field at all.
    """
    found: set[str] = set()
    for filename in _FILENAME.findall(payload):
        if filename.endswith(".whl"):
            parts = filename[: -len(".whl")].split("-")
            if len(parts) >= 2:
                found.add(parts[1])
        elif filename.endswith(".tar.gz"):
            stem = filename[: -len(".tar.gz")]
            if "-" in stem:
                found.add(stem.split("-", 1)[1])
    return found


def _fetch(url: str, accept: str | None = None) -> str:
    request = urllib.request.Request(url)
    if accept:
        request.add_header("Accept", accept)
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def read_index(name: str) -> dict[str, set[str]]:
    """Both canonical representations, at the canonical URL, in one round."""
    url = INDEX.format(name=name)
    return {
        "html": versions_from_html(_fetch(url)),
        "json": versions_from_json(_fetch(url, JSON_ACCEPT)),
    }


def check_the_instrument(round_number: int, seen: dict[str, set[str]]) -> None:
    """Both controls, before any verdict is drawn from the round."""
    for representation, versions in seen.items():
        if len(versions) < VERSION_FLOOR:
            raise SystemExit(
                f"refusing: round {round_number}'s {representation} representation held "
                f"{len(versions)} versions, under the floor of {VERSION_FLOOR}. An empty "
                "page, an error body and a parser that stopped matching all read like a "
                "project with nothing published, and none of them is a reading"
            )
        if CONTROL_VERSION in versions:
            raise SystemExit(
                f"refusing: round {round_number}'s {representation} representation reports "
                f"{CONTROL_VERSION} as published. That version does not exist, so this probe "
                "cannot report absence and its verdict would mean nothing"
            )


def verdict(version: str, rounds: list[dict[str, set[str]]]) -> tuple[int, str]:
    """Published, missing, or lagging - and only the middle one is news.

    Absence needs every representation in every round to agree, because a version published
    minutes ago reads absent in one of them and that is the lag rather than the state.
    """
    present = [
        representation
        for index, seen in enumerate(rounds)
        for representation, versions in seen.items()
        if version in versions
    ]
    total = sum(len(seen) for seen in rounds)
    if len(present) == total:
        return 0, f"{version} is on PyPI, in every representation of every round"
    if not present:
        return 1, (
            f"{version} is the version on this branch and PyPI does not have it, in either "
            f"representation of any of the {len(rounds)} rounds.\n"
            "That is either a release that was prepared and never tagged - which `main` "
            "carried for fifteen days once - or\na tag that was cut and did not publish, "
            "which §3B.7 records happening when the `v` was left off the tag name."
        )
    return 0, (
        f"{version} is present in {len(present)} of {total} readings and absent in the rest. "
        "That is §3B.9's\nlag rather than news: the two representations are different CDN "
        "objects and disagree in both\ndirections for minutes after a release. Nothing is "
        "reported, because crying wolf on this is worse\nthan not asking."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Is this branch's version the one PyPI has?")
    parser.add_argument("--name", default="pyplatypus")
    parser.add_argument("--rounds", type=int, default=2, help="§3B.9's `twice` is the floor")
    parser.add_argument("--gap", type=float, default=20.0, help="seconds between rounds")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="the repository root",
    )
    arguments = parser.parse_args(argv)

    version = declared_version(arguments.root)
    print(f"the version on this branch: {version}")

    rounds: list[dict[str, set[str]]] = []
    for number in range(1, arguments.rounds + 1):
        if number > 1:
            time.sleep(arguments.gap)
        seen = read_index(arguments.name)
        check_the_instrument(number, seen)
        rounds.append(seen)
        print(
            f"round {number}: html={len(seen['html'])} versions, json={len(seen['json'])}, "
            f"{version} present in "
            f"{[r for r, v in seen.items() if version in v] or 'neither'}, "
            f"control {CONTROL_VERSION} absent in both"
        )

    # Deliberately no "newest version" line: ordering PEP 440 pre-releases needs a real
    # parser, and a wrong one here would be a decorative number in a refusal - which §4 has
    # as its own category. The per-round counts above are the reading.
    code, sentence = verdict(version, rounds)
    print(f"\n{sentence}")
    return code


if __name__ == "__main__":
    sys.exit(main())

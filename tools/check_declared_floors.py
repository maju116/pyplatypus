"""Is a declared floor the floor a resolution produces? `pyplatypus#495`.

`numpy>=1.24` was declared and `lowest-direct` installs **1.24.4**, because
`albumentations 1.4.23` requires `numpy>=1.24.4`. `pydantic>=2.7` is the same shape and
`timm>=1.0` is a different one: there is no `timm 1.0.0`, `1.0.1` or `1.0.2`, so that
boundary names a release nobody published.

Nobody is handed a broken environment by any of them - a stricter requirement wins, so a user
gets the higher version whatever this manifest says. What they cost is that **a floor masked
by somebody else's floor begins binding the day the mask lifts, untested**, and `#488` is the
reason that is not hypothetical: its defect was found at numpy 1.24.4 while the manifest
claimed 1.24, and the two were never compared.

## Why this is not a test, and not a second copy of anybody's requirements

Deciding whether a floor is reachable means resolving, and resolving means the network, which
`#488`'s own reading says a test must not need. Writing the true floors down beside the
declared ones would be a §3F pair with the copy on the wrong side: a hand-maintained table of
what somebody else's manifest currently requires, wrong the day they publish.

So this runs where the resolution already happened - the `floors (lowest-direct)` job, which
resolves the whole set and already prints it - and it **derives** the classification by asking
the installed distributions who requires the package above our own floor. Nothing here
restates a third-party requirement.

## A marker has to be EVALUATED rather than stripped, which cost this script's first reading

Asked about `numpy>=1.24` it named four raisers, two of which do not apply: on Python 3.11
`opencv-python-headless` requires `numpy>=1.26.0` only `python_version >= "3.12"` - its
applicable bound is 1.23.5, which is BELOW this floor - and `networkx` requires `numpy>=1.25`
only for `extra == "default"`, which nothing selected. So a bound read with its marker thrown
away over-reports, which is the ALARMING direction and the rarer one: a floor would be
recorded as somebody else's problem when nobody raised it at all.

`packaging` does that evaluation and is not optional here: a fallback that considered only
unmarked requirements would UNDER-report, and an under-reported raiser turns into a verdict
of `OURS` against a manifest that is fine. One mode with a refusal is better than two modes
where the quiet one is wrong, so this refuses when `packaging` is absent. It is present in
every environment this runs in, because `matplotlib` requires it.

## What each verdict means

    at the floor   the resolution gives exactly what is declared
    raised by X    something installed requires it above our floor. NOT ours: a dependency
                   raising its own floor is not this package's defect, and a job that goes
                   red when somebody else publishes is what `#475` took off the required list
    OURS           it differs and nothing asked for more, so the declared boundary is not
                   obtainable here at all - a release that does not exist, or no wheel for
                   this interpreter. That is a claim in our own manifest, and it exits 1
    not installed  an extra this job did not select

## `OURS` is only a verdict in a lowest-direct resolution, and the script will not guess

Run in this project's ordinary environment it found **every** floor above its declared value
with nothing raising any of them - numpy 2.4.6 against `>=1.24`, torch 2.7.1 against `>=2.7` -
and said so, which is a wall of defects about a manifest that is fine. The verdict depends on
a premise the installed metadata cannot state.

So the caller asserts it with `--resolved-at-floors`, because the job is the one place that
knows - and **the assertion carries its own control**: with the flag set and NOT ONE floor met
exactly, the premise is false whatever was passed, and that refuses rather than reporting.
Without the flag the table and the arithmetic are printed and no verdict of `OURS` is reached,
so running it by hand is useful and cannot be mistaken for the check.

Read-only: no network, no write, nothing irreversible.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import pathlib
import re
import tomllib

try:
    from packaging.markers import (
        InvalidMarker,
        Marker,
        UndefinedComparison,
        UndefinedEnvironmentName,
    )

    _MARKER_ERRORS: tuple[type[Exception], ...] = (
        InvalidMarker,
        UndefinedComparison,
        UndefinedEnvironmentName,
        ValueError,
    )
except ImportError:  # pragma: no cover - refused in main() rather than worked around
    Marker = None  # type: ignore[assignment]
    _MARKER_ERRORS = (ValueError,)

# `>=` only. A floor is the lower bound; `<` ceilings are a different claim and the
# `pascal` extra's `torch<2.8` is deliberately not this script's subject.
_FLOOR = re.compile(r"^([A-Za-z0-9._-]+)\s*>=\s*([0-9][0-9A-Za-z.*+!-]*)")
# A requirement's own lower bound, wherever it sits in the specifier set.
_LOWER = re.compile(r">=\s*([0-9][0-9A-Za-z.*+!-]*)")


def normalise(name: str) -> str:
    """PEP 503's name, so `huggingface_hub` and `huggingface-hub` are one package."""
    return re.sub(r"[-_.]+", "-", name).lower()


def as_tuple(version: str) -> tuple[int, ...]:
    """`13` and `13.0.0` are one version, and `2.7.0+cpu` is `2.7.0`.

    Padding rather than `packaging.Version` so this depends on nothing: the floors job
    installs what the manifest asks for and a comparison that needs a fifteenth package is
    a comparison that can fail for a reason that is not its subject.
    """
    core = version.split("+")[0].split("rc")[0]
    parts: list[int] = []
    for piece in core.split("."):
        digits = re.match(r"^\d+", piece)
        if digits is None:
            break
        parts.append(int(digits.group()))
    while len(parts) < 4:
        parts.append(0)
    return tuple(parts[:4])


def declared_floors(root: pathlib.Path) -> dict[str, str]:
    """Every `>=` floor the manifest declares, excluding `dev`.

    `dev` is excluded for the reason the job's own comment gives: the claim being tested is
    about what the package NEEDS, and the test tooling is not part of that.
    """
    manifest = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = manifest["project"]
    requirements = list(project.get("dependencies", []))
    for extra, items in (project.get("optional-dependencies") or {}).items():
        if extra != "dev":
            requirements += list(items)
    floors: dict[str, str] = {}
    for raw in requirements:
        found = _FLOOR.match(raw.strip())
        if found is None:
            continue
        floors.setdefault(normalise(found.group(1)), found.group(2))
    return floors


def installed_versions() -> dict[str, str]:
    """What is actually importable here, by PEP 503 name."""
    versions: dict[str, str] = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if name:
            versions.setdefault(normalise(name), dist.version)
    return versions


def _applies(marker: str) -> bool:
    """Does this environment marker hold here?

    `extra` is given as empty on purpose: this script asks what the INSTALLED set requires,
    and an `extra == "default"` bound belongs to an extra nobody selected. A marker that
    cannot be parsed is treated as applying, which over-reports a raiser rather than
    inventing a defect - the direction that costs a sentence instead of an issue.
    """
    try:
        return bool(Marker(marker.strip()).evaluate({"extra": ""}))
    except _MARKER_ERRORS:
        # Named rather than blind: a marker can be unparseable, compare two things that
        # cannot be compared, or mention a variable this environment does not define. All
        # three are reasons to over-report a raiser rather than to invent a defect.
        return True


def raised_by(package: str, floor: str) -> list[tuple[str, str]]:
    """Which installed distributions require `package` above `floor`.

    This is the half that keeps the script from holding a second copy of anybody's
    requirements: the answer comes out of the installed metadata rather than out of a table.
    """
    wanted = as_tuple(floor)
    found: list[tuple[str, str]] = []
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if not name or normalise(name) == package:
            continue
        for raw in dist.requires or []:
            # `albumentations` names it as `numpy>=1.24.4`; a marker follows a semicolon.
            head, _, marker = raw.partition(";")
            target = re.match(r"^([A-Za-z0-9._-]+)", head.strip())
            if target is None or normalise(target.group(1)) != package:
                continue
            if marker.strip() and not _applies(marker):
                # `numpy>=1.26.0; python_version >= "3.12"` is not a requirement on 3.11,
                # and `extra == "default"` is not one unless somebody selected that extra.
                continue
            for bound in _LOWER.findall(head):
                if as_tuple(bound) > wanted:
                    found.append((name, head.strip()))
                    break
    return sorted(set(found))


def rows(floors: dict[str, str], installed: dict[str, str]) -> list[tuple[str, ...]]:
    """One row per declared floor: name, declared, resolved, verdict, detail."""
    out: list[tuple[str, ...]] = []
    for package in sorted(floors):
        floor = floors[package]
        version = installed.get(package)
        if version is None:
            out.append((package, floor, "-", "not installed", "an extra this run did not select"))
            continue
        if as_tuple(version) == as_tuple(floor):
            out.append((package, floor, version, "at the floor", ""))
            continue
        raisers = raised_by(package, floor)
        if raisers:
            detail = "; ".join(f"{who} requires {what}" for who, what in raisers)
            out.append((package, floor, version, "raised by", detail))
        else:
            out.append(
                (
                    package,
                    floor,
                    version,
                    "OURS",
                    "nothing asked for more, so this boundary is not obtainable here",
                )
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="the repository root")
    parser.add_argument(
        "--resolved-at-floors",
        action="store_true",
        help="assert this environment was resolved with --resolution lowest-direct, which is "
        "what makes a difference nobody raised a defect rather than an ordinary install",
    )
    args = parser.parse_args(argv)

    if Marker is None:
        print("refusing: `packaging` is not importable, so an environment marker cannot be")
        print("evaluated - and a bound read without its marker turns a floor nobody raised")
        print("into one somebody did, or the reverse. Run this where the resolution ran.")
        return 2

    root = pathlib.Path(args.root)
    floors = declared_floors(root)
    installed = installed_versions()

    # The instrument has to have reached something. An empty census prints an empty table
    # and reads exactly like a manifest with nothing wrong in it.
    if not floors:
        print("refusing: the manifest declares no `>=` floor at all, which is not a state")
        print("this package has ever been in - read pyproject.toml before believing this")
        return 2
    if not any(package in installed for package in floors):
        print(f"refusing: none of the {len(floors)} declared packages is installed here.")
        print("This script answers about the environment it runs in, and this one has no")
        print("dependencies in it - run it where the resolution happened.")
        return 2

    table = rows(floors, installed)
    width = max(len(row[0]) for row in table)
    print(f"{'package':{width}}  {'declared':>10}  {'resolved':>12}  verdict")
    for package, floor, version, verdict, detail in table:
        print(f"{package:{width}}  {'>=' + floor:>10}  {version:>12}  {verdict}")
        if detail:
            print(f"{'':{width}}  {'':>10}  {'':>12}    {detail}")

    ours = [row for row in table if row[3] == "OURS"]
    raised = [row for row in table if row[3] == "raised by"]
    met = sum(1 for r in table if r[3] == "at the floor")
    print()
    print(
        f"{len(table)} declared floors: {met} at the floor, "
        f"{len(raised)} raised by another requirement, {len(ours)} ours."
    )
    if raised:
        print("A floor another package raises is not this package's defect. It is recorded")
        print("because a masked floor starts binding, untested, the day the mask lifts.")
    if not args.resolved_at_floors:
        print()
        print("No verdict reached: --resolved-at-floors was not given, so this run cannot")
        print("tell a floor nobody could obtain from a floor nobody asked for. The table")
        print("above is a reading about THIS environment rather than about the manifest.")
        return 0

    # The assertion's own control, and it is a COMPARISON rather than a threshold because
    # the comparison has an argument: `lowest-direct` lowers every direct requirement, so a
    # resolved version can only sit above its floor if something else raised it - and that
    # classifies as `raised by`. So in a true floors resolution every row is `at the floor`
    # or `raised by`, and `OURS` is rare by construction. More of them than floors met means
    # the premise is false whatever was passed.
    #
    # `met == 0` was the first version of this and one coincidence defeats it: measured in
    # this project's ordinary environment, `pillow` happens to sit at 13.0.0 against a floor
    # of `>=13`, so one row read as a met floor and ten were reported as defects.
    if len(ours) > met:
        print()
        print(f"refusing: --resolved-at-floors was given, {met} of {len(table)} floors are met")
        print(f"and {len(ours)} differ with nothing raising them. No lowest-direct resolution")
        print("looks like that - every verdict here would be about this environment rather")
        print("than about the manifest. Run it where the resolution ran.")
        return 2

    if ours:
        print()
        for package, floor, version, _, _ in ours:
            print(f"refusing: {package}>={floor} is declared and the resolution gives {version},")
            print("and nothing installed asked for more - so no release occupies that")
            print("boundary on this interpreter. Declare one that does.")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

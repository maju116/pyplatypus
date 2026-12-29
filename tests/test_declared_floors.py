"""The classification in `tools/check_declared_floors.py`. `pyplatypus#495`.

The script answers about the environment it runs in, and the environment that makes its
answer interesting is the `floors (lowest-direct)` job's rather than this one. So what is
tested here is everything that decides what a difference MEANS: the version comparison, the
name normalisation, which requirements count as raising a floor, and the two refusals.

`test_a_marker_that_does_not_apply_is_not_a_raiser` is the one that matters, and it is the
defect the script's first reading had. Asked about `numpy>=1.24` it named four raisers, two
of which do not apply here: `opencv-python-headless` requires `numpy>=1.26.0` only on Python
3.12 and above, and `networkx` requires `numpy>=1.25` only for an extra nothing selected. A
bound read with its marker stripped over-reports, which records a floor as somebody else's
problem when nobody raised it - the ALARMING direction, and the one nobody is braced for.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import check_declared_floors as floors

ROOT = pathlib.Path(__file__).resolve().parents[1]


class _Dist:
    """What `importlib.metadata.distributions()` yields, reduced to what the script reads."""

    def __init__(self, name: str, version: str, requires: list[str] | None = None) -> None:
        self.metadata = {"Name": name}
        self.version = version
        self.requires = requires or []


def _installed(monkeypatch: pytest.MonkeyPatch, dists: list[_Dist]) -> None:
    monkeypatch.setattr(floors.md, "distributions", lambda: list(dists))


# --- the version comparison, which is where `pillow>=13` lives ------------------------


def test_thirteen_and_thirteen_zero_zero_are_one_version() -> None:
    """`pillow>=13` resolves to `13.0.0`, and a string comparison calls that a difference.

    This is not hypothetical: the first census taken by hand reported pillow as ABOVE its
    floor for exactly that reason, which is the instrument rather than the manifest.
    """
    assert floors.as_tuple("13") == floors.as_tuple("13.0.0")
    assert floors.as_tuple("1.24") == floors.as_tuple("1.24.0")
    assert floors.as_tuple("1.24") != floors.as_tuple("1.24.4")


def test_a_local_version_is_not_part_of_the_comparison() -> None:
    """torch resolves to `2.7.0+cpu` on the CPU index and the floor is `2.7`."""
    assert floors.as_tuple("2.7.0+cpu") == floors.as_tuple("2.7")


def test_a_name_is_compared_by_its_pep_503_form() -> None:
    """The manifest says `huggingface_hub` and the distribution says `huggingface-hub`."""
    assert floors.normalise("huggingface_hub") == floors.normalise("huggingface-hub")
    assert floors.normalise("scikit-image") == floors.normalise("scikit_image")


# --- what the manifest declares ------------------------------------------------------


def test_the_dev_extra_is_excluded_and_the_shipping_ones_are_not(tmp_path: pathlib.Path) -> None:
    """`dev` holds the test tooling, which is not what this package NEEDS.

    The job's own comment makes that argument: `lowest-direct` took `pytest-cov`, `build`
    and `twine` to 0.6, 0.0.1 and 1.0.1 - versions nobody has claimed anything about, in a
    job whose subject is claims.
    """
    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'name = "x"\n'
        'dependencies = ["numpy>=1.24", "torch>=2.7"]\n'
        "[project.optional-dependencies]\n"
        'dev = ["pytest>=9.1.1"]\n'
        'hub = ["huggingface_hub>=0.30"]\n',
        encoding="utf-8",
    )
    found = floors.declared_floors(tmp_path)
    assert found == {"numpy": "1.24", "torch": "2.7", "huggingface-hub": "0.30"}
    assert "pytest" not in found


def test_a_requirement_with_no_lower_bound_is_not_a_floor(tmp_path: pathlib.Path) -> None:
    """`pytest-cov` and `build` carry no floor at all, so there is nothing to compare."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = ["build", "twine", "numpy>=1.24"]\n',
        encoding="utf-8",
    )
    assert floors.declared_floors(tmp_path) == {"numpy": "1.24"}


def test_the_reader_works_against_this_repository_rather_than_only_a_fixture() -> None:
    """A parser that only ever meets its own fixtures is a parser about fixtures.

    The count is asserted as a floor rather than as a figure, because a dependency added
    next month should not fail this - what must not happen is the reader finding nothing.
    """
    found = floors.declared_floors(ROOT)
    assert len(found) >= 12
    assert found["numpy"] == "1.24"
    assert found["torch"] == "2.7"
    assert "pytest" not in found


def test_the_timm_floor_names_a_release_that_exists() -> None:
    """`timm>=1.0` was declared and there is no `timm 1.0.0`, `1.0.1` or `1.0.2`.

    Measured against the index on 2026-12-29: all three refuse by name, and `1.0.3` is the
    lowest release in that series - so the two specifiers resolve identically and the
    correction changes nothing about any environment. What it changes is that the boundary
    now names something, which is what lets `OURS` mean a defect rather than a known red.
    """
    assert floors.declared_floors(ROOT)["timm"] == "1.0.3"


# --- who raised a floor, which is the whole of the classification ---------------------


def test_a_requirement_above_our_floor_is_a_raiser(monkeypatch: pytest.MonkeyPatch) -> None:
    """`albumentations` requires `numpy>=1.24.4` against a declared `numpy>=1.24`."""
    _installed(
        monkeypatch,
        [
            _Dist("numpy", "1.24.4"),
            _Dist("albumentations", "1.4.23", ["numpy>=1.24.4"]),
        ],
    )
    assert floors.raised_by("numpy", "1.24") == [("albumentations", "numpy>=1.24.4")]


def test_a_requirement_at_or_below_our_floor_is_not_a_raiser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Python 3.11 opencv's applicable bound is 1.23.5, which is BELOW this floor."""
    _installed(
        monkeypatch,
        [
            _Dist("numpy", "1.24.4"),
            _Dist("opencv-python-headless", "4.10", ["numpy>=1.23.5"]),
        ],
    )
    assert floors.raised_by("numpy", "1.24") == []


def test_a_marker_that_does_not_apply_is_not_a_raiser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decisive one, and the script's own first defect.

    `numpy>=1.26.0; python_version >= "3.12"` is not a requirement on 3.11, and reading it
    as one records the floor as raised by a package that asked for nothing.
    """
    _installed(
        monkeypatch,
        [
            _Dist("numpy", "1.24.4"),
            _Dist("opencv-python-headless", "4.10", ['numpy>=1.26.0; python_version >= "99.0"']),
        ],
    )
    assert floors.raised_by("numpy", "1.24") == []


def test_a_bound_behind_an_extra_nobody_selected_is_not_a_raiser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`networkx` requires `numpy>=1.25` only for `extra == "default"`."""
    _installed(
        monkeypatch,
        [
            _Dist("numpy", "1.24.4"),
            _Dist("networkx", "3.2", ['numpy>=1.25; extra == "default"']),
        ],
    )
    assert floors.raised_by("numpy", "1.24") == []


def test_a_marker_that_DOES_apply_is_still_a_raiser(monkeypatch: pytest.MonkeyPatch) -> None:
    """The negative control of the two above: skipping every marked bound under-reports.

    An under-reported raiser becomes a verdict of OURS against a manifest that is fine,
    which is why the marker is evaluated rather than ignored.
    """
    _installed(
        monkeypatch,
        [
            _Dist("numpy", "1.24.4"),
            _Dist("somepkg", "1.0", ['numpy>=1.24.4; python_version >= "3.0"']),
        ],
    )
    assert floors.raised_by("numpy", "1.24") == [("somepkg", "numpy>=1.24.4")]


def test_a_package_does_not_raise_its_own_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """numpy's own metadata must not make numpy its own raiser."""
    _installed(monkeypatch, [_Dist("numpy", "1.24.4", ["numpy>=1.99"])])
    assert floors.raised_by("numpy", "1.24") == []


def test_an_unparseable_marker_is_treated_as_applying() -> None:
    """Over-reporting a raiser costs a sentence; inventing a defect costs an issue."""
    assert floors._applies("this is not a marker") is True
    assert floors._applies('python_version >= "3.0"') is True
    assert floors._applies('python_version >= "99.0"') is False


# --- the verdicts, and both refusals --------------------------------------------------


def test_a_difference_nobody_asked_for_is_OURS(monkeypatch: pytest.MonkeyPatch) -> None:
    _installed(monkeypatch, [_Dist("timm", "1.0.3")])
    verdicts = floors.rows({"timm": "1.0"}, {"timm": "1.0.3"})
    assert [row[3] for row in verdicts] == ["OURS"]


def test_a_difference_somebody_asked_for_is_NOT_ours(monkeypatch: pytest.MonkeyPatch) -> None:
    _installed(
        monkeypatch,
        [
            _Dist("pydantic", "2.9.2"),
            _Dist("albumentations", "1.4.23", ["pydantic>=2.9.2"]),
        ],
    )
    verdicts = floors.rows({"pydantic": "2.7"}, {"pydantic": "2.9.2"})
    assert verdicts[0][3] == "raised by"
    assert "albumentations" in verdicts[0][4]


def test_a_package_this_run_did_not_select_is_neither(monkeypatch: pytest.MonkeyPatch) -> None:
    """`hub` and `encoders` are extras, and a run without them has nothing to compare."""
    _installed(monkeypatch, [])
    verdicts = floors.rows({"timm": "1.0.3"}, {})
    assert verdicts[0][3] == "not installed"


def test_a_manifest_with_no_floors_is_REFUSED(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty census prints an empty table and reads like a manifest with nothing wrong.

    The MESSAGE is asserted rather than the exit code, and that is not pedantry: the second
    refusal below also answers 2 on an empty manifest, because `any()` over no packages is
    false - so a test reading the code alone passes with this refusal deleted. It was
    measured surviving exactly that mutation. The two diagnoses are different things, and a
    reader told *none of your dependencies is installed* about an empty manifest has been
    sent to the wrong file.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = []\n', encoding="utf-8"
    )
    assert floors.main(["--root", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "declares no `>=` floor" in out
    assert "is installed here" not in out


def test_an_environment_with_none_of_them_installed_is_REFUSED(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run anywhere but the resolution, every row reads `not installed` and says nothing."""
    _installed(monkeypatch, [])
    assert floors.main(["--root", str(ROOT)]) == 2
    out = capsys.readouterr().out
    assert "refusing" in out
    assert "run it where the resolution happened" in out.lower()


def test_this_repository_as_it_stands_has_no_floor_of_its_own_to_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The receipt for the correction: every declared floor is either met or raised.

    Built from the manifest rather than from an environment, because this suite runs at the
    NEWEST versions and the question is about the lowest ones. A floor whose resolved
    version equals the declared one needs no raiser; the two that differ must each name one.
    """
    _installed(
        monkeypatch,
        [
            _Dist("numpy", "1.24.4"),
            _Dist("pydantic", "2.9.2"),
            _Dist("timm", "1.0.3"),
            _Dist("albumentations", "1.4.23", ["numpy>=1.24.4", "pydantic>=2.9.2"]),
        ],
    )
    declared = floors.declared_floors(ROOT)
    resolved = {"numpy": "1.24.4", "pydantic": "2.9.2", "timm": "1.0.3"}
    verdicts = floors.rows({k: declared[k] for k in resolved}, resolved)
    assert sorted(row[3] for row in verdicts) == ["at the floor", "raised by", "raised by"]


# --- the premise the verdict rests on -------------------------------------------------


def test_without_the_assertion_no_verdict_is_reached(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run in an ordinary environment it finds every floor above its value and none raised.

    Measured in this project's own: 1 of 14 met, 10 with nothing raising them. Reported as
    defects that is a wall about a manifest which is fine, so the verdict needs a premise
    the installed metadata cannot state and the caller has to assert it.
    """
    _installed(monkeypatch, [_Dist("numpy", "2.4.6"), _Dist("torch", "2.7.1")])
    assert floors.main(["--root", str(ROOT)]) == 0
    assert "No verdict reached" in capsys.readouterr().out


def test_the_assertion_carries_its_own_control(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A flag that is simply believed is a check that can be switched off by forgetting it.

    `lowest-direct` lowers every direct requirement, so a resolved version sits above its
    floor only when something raised it - which classifies as `raised by`. More `OURS` rows
    than met floors therefore means the premise is false whatever was passed.
    """
    _installed(monkeypatch, [_Dist("numpy", "2.4.6"), _Dist("torch", "2.7.1")])
    assert floors.main(["--root", str(ROOT), "--resolved-at-floors"]) == 2
    out = capsys.readouterr().out
    assert "refusing" in out
    assert "lowest-direct resolution" in out


def test_one_coincidental_match_does_not_satisfy_that_control(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first version asked for `met == 0` and `pillow 13.0.0` defeated it.

    In this project's ordinary environment pillow sits exactly at `>=13`, so a count of zero
    met floors was never reached and ten rows were reported as defects behind one true row.
    """
    _installed(
        monkeypatch,
        [
            _Dist("pillow", "13.0.0"),
            _Dist("numpy", "2.4.6"),
            _Dist("torch", "2.7.1"),
            _Dist("pydantic", "2.12.0"),
        ],
    )
    assert floors.main(["--root", str(ROOT), "--resolved-at-floors"]) == 2
    assert "1 of" in capsys.readouterr().out


def test_a_real_floors_resolution_passes_the_control_and_the_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The positive half: the environment CI actually builds reaches a verdict of clean.

    Twelve of fourteen at the floor and two raised, which is what `floors (lowest-direct)`
    resolves today - so the control passing is not an accident of this fixture being small.
    """
    declared = floors.declared_floors(ROOT)
    dists = [
        _Dist(name, floor) for name, floor in declared.items() if name not in {"numpy", "pydantic"}
    ]
    dists += [
        _Dist("numpy", "1.24.4"),
        _Dist("pydantic", "2.9.2"),
        _Dist("albumentations", "1.4.23", ["numpy>=1.24.4", "pydantic>=2.9.2"]),
    ]
    _installed(monkeypatch, dists)
    assert floors.main(["--root", str(ROOT), "--resolved-at-floors"]) == 0
    out = capsys.readouterr().out
    assert "0 ours" in out


def test_a_floor_nobody_raised_still_fails_once_the_premise_holds(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The control must not have made the check unable to fail, which is the whole risk.

    Same environment as the row above with `timm` put back to the boundary that names no
    release - one OURS against twelve met, so the premise holds and the verdict is reached.
    """
    declared = dict(floors.declared_floors(ROOT))
    declared["timm"] = "1.0"
    dists = [
        _Dist(name, floor)
        for name, floor in declared.items()
        if name not in {"numpy", "pydantic", "timm"}
    ]
    dists += [
        _Dist("numpy", "1.24.4"),
        _Dist("pydantic", "2.9.2"),
        _Dist("timm", "1.0.3"),
        _Dist("albumentations", "1.4.23", ["numpy>=1.24.4", "pydantic>=2.9.2"]),
    ]
    _installed(monkeypatch, dists)
    monkeypatch.setattr(floors, "declared_floors", lambda root: declared)
    assert floors.main(["--root", str(ROOT), "--resolved-at-floors"]) == 1
    assert "no release occupies that" in capsys.readouterr().out

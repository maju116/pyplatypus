"""The saliency harness, held to a scalar whose answer is arithmetic rather than a model.

**Every bound in this file is measured and both of its ends are written down**, which is the
rule this project pays for in both directions: a bound above the defect passes on broken
code, and a bound below the noise condemns working code.

The central case needs no network at all. The scalar is the sum of the pixels inside a known
16x16 square of a 64x64 image, so what a perfect saliency map is, and what a map that knows
nothing scores, are both computable in closed form: removing the square's pixels first takes
the scalar to zero after 6.25% of the image, and removing pixels in an order uncorrelated
with the square takes it down linearly. That is a positive control with no trained weights in
it, and it is stronger than any comparison against a model, because the right answer is not
in question.

**The blind case is a test rather than a warning**, and it exists because a measurement
caught this module's own default: a Gaussian blur preserves the local mean, so against a
summed scalar it removes nothing and all three maps score the unperturbed value. `span` is
what says so, and a test holds it to that.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyplatypus.explain import (
    ExplainError,
    deletion_curve,
    edge_magnitude,
    insertion_curve,
    map_similarity,
    noise_map,
    occlusion_cost,
    occlusion_map,
    pointing_game,
)

SIDE = 64
BOX = (slice(24, 40), slice(24, 40))
#: The square is 256 of 4096 pixels. Written here because three tests reason from it.
BOX_SHARE = 0.0625


@pytest.fixture
def image() -> np.ndarray:
    return np.random.default_rng(0).random((SIDE, SIDE, 1))


def box_sum(frames: np.ndarray) -> np.ndarray:
    """The scalar: what is inside the square, and nothing else can matter by construction."""
    return frames[:, BOX[0], BOX[1], :].sum(axis=(1, 2, 3))


@pytest.fixture
def perfect() -> np.ndarray:
    saliency = np.zeros((SIDE, SIDE))
    saliency[BOX] = 1.0
    return saliency


@pytest.fixture
def truth() -> np.ndarray:
    mask = np.zeros((SIDE, SIDE), dtype=bool)
    mask[BOX] = True
    return mask


def test_a_perfect_map_and_a_map_that_knows_nothing_land_where_the_arithmetic_says(image, perfect):
    """The positive control, in closed form rather than against a model.

    Measured: unperturbed 123.157, perfect 3.895 (3.2% of it), noise 64.093 (52%). The
    bounds are 10% and 40-60%, which sits three times above the perfect reading and leaves
    the linear prediction its own slack - a map uncorrelated with the square takes the
    scalar down in proportion to the pixels removed, so half is the prediction and not an
    observation to be matched exactly.
    """
    good = deletion_curve(box_sum, image, perfect, steps=SIDE, replacement="zero")
    blind = deletion_curve(
        box_sum, image, noise_map((SIDE, SIDE), seed=1), steps=SIDE, replacement="zero"
    )
    unperturbed = good["unperturbed"]

    assert good["auc"] < 0.10 * unperturbed
    assert 0.40 * unperturbed < blind["auc"] < 0.60 * unperturbed
    # The ordering is the whole claim and it is asserted separately from the bounds: a
    # harness whose two readings are both inside their windows and in the wrong order would
    # pass every line above.
    assert good["auc"] < blind["auc"]


def test_insertion_is_the_other_end_of_the_same_question(image, perfect):
    """A perfect map recovers the answer almost immediately, so its area is near the top.

    Reported separately from deletion because the two can disagree: deletion is satisfied by
    a map that finds anything the scalar is brittle to, insertion asks whether those pixels
    are ENOUGH. Measured at 119.262 against an unperturbed 123.157, which is 96.8%.
    """
    recovered = insertion_curve(box_sum, image, perfect, steps=SIDE, replacement="zero")
    assert recovered["auc"] > 0.90 * recovered["unperturbed"]
    # **The three lines above are satisfied by a function that inserts nothing**, which a
    # mutation found rather than a reading: starting from the image instead of the baseline
    # leaves the scalar at its unperturbed value at every step, and an area equal to that
    # value clears a bound asking for 90% of it. So the curve has to be shown to MOVE, and
    # to start where the baseline puts it - which is the same figure the blur case needed.
    assert recovered["span"] > 0.90 * recovered["unperturbed"]
    assert recovered["values"][0] < 0.10 * recovered["unperturbed"]


def test_occlusion_recovers_the_square_and_the_two_degenerate_maps_do_not(image, truth):
    """The comparison `#484` says the harness is accepted on, run as a test.

    Occlusion is the yardstick, a Sobel and uniform noise are the two maps that know nothing.
    Measured: occlusion's deletion area 3.738 against the perfect map's 3.895, and the Sobel
    and the noise at 64.398 and 64.093 - so the real method is an order of magnitude below
    both, which is the direction that matters. The bound is a factor of five, measured at a
    factor of seventeen.
    """
    occlusion = occlusion_map(box_sum, image, patch=16, stride=8, replacement="zero")
    degenerate = {
        "sobel": edge_magnitude(image),
        "noise": noise_map((SIDE, SIDE), seed=1),
    }

    real = deletion_curve(box_sum, image, occlusion, steps=SIDE, replacement="zero")["auc"]
    for name, saliency in degenerate.items():
        other = deletion_curve(box_sum, image, saliency, steps=SIDE, replacement="zero")["auc"]
        assert real * 5 < other, f"{name} was not separated from occlusion"

    # And the peak lands on the thing, which is a different question from the curve: a map
    # can rank the square's pixels highest in aggregate and still peak outside it.
    assert pointing_game(occlusion, truth)["hit"]
    for name, saliency in degenerate.items():
        assert not pointing_game(saliency, truth)["hit"], f"{name} hit by accident"


def test_span_says_when_the_replacement_removed_nothing(image, perfect):
    """The figure that keeps a blind reading from looking like a measurement.

    `blur` against a summed scalar takes nothing away: measured, the span is 3.071 against an
    unperturbed 123.157, which is 2.5%, while `zero` spans the whole value. Both ends are in
    the bounds - 10% is three times the blind reading and `zero`'s span is asserted at 99% of
    the value rather than exactly, because the last step removes every pixel and the scalar's
    floor is zero only when the replacement is.
    """
    blind = deletion_curve(box_sum, image, perfect, steps=SIDE, replacement="blur")
    sighted = deletion_curve(box_sum, image, perfect, steps=SIDE, replacement="zero")

    assert blind["span"] < 0.10 * blind["unperturbed"]
    assert sighted["span"] > 0.99 * sighted["unperturbed"]
    # The trap this figure exists for: the areas say the blind one is WORSE, which reads as a
    # bad map rather than as an absent measurement.
    assert blind["auc"] > sighted["auc"]


def test_occlusion_is_fair_across_the_frame_rather_than_to_the_sliding_window():
    """Two identical objects, one in the corner and one in the middle, must not be ranked
    apart by how often the patch happened to cover them.

    **The first version of this test put ONE object in the corner and could not fail**, which
    a mutation said and a reading did not: with the scalar zero everywhere else, only patches
    touching that object produce any drop at all, the rest of the map is exactly 0.0, and
    there is nothing for a sum-versus-mean distortion to reorder. The difference only exists
    where important pixels have DIFFERENT coverage, so the case needs two of them.

    Measured on both arms, which is what makes the bound a claim rather than a fitted number:
    dividing by the coverage gives a centre-to-corner ratio of 0.7434, and summing gives
    1.8990. The threshold is 1.0 - the centre must not out-score an identical corner - which
    sits 26% above the real reading and 90% below the mutant's.
    """
    side = 64
    corner = (slice(0, 12), slice(0, 12))
    centre = (slice(26, 38), slice(26, 38))
    image = np.random.default_rng(5).random((side, side, 1))

    def two_squares(frames: np.ndarray) -> np.ndarray:
        return frames[:, corner[0], corner[1], :].sum(axis=(1, 2, 3)) + frames[
            :, centre[0], centre[1], :
        ].sum(axis=(1, 2, 3))

    saliency = occlusion_map(two_squares, image, patch=16, stride=8, replacement="zero")
    assert saliency[centre].mean() < saliency[corner].mean()


def test_the_stated_cost_is_the_cost_actually_paid(image):
    """`occlusion_cost` is prose with a number in it, so a test holds it to the measurement.

    §3C's rule about a measured number in prose, applied to a docstring's own figure: the
    cost is published so a caller can decide before paying it, and a published cost that
    drifts from the real one is worse than none.
    """
    calls = []

    def counted(frames: np.ndarray) -> np.ndarray:
        calls.append(len(frames))
        return box_sum(frames)

    occlusion_map(counted, image, patch=16, stride=8, replacement="zero")
    assert sum(calls) == occlusion_cost((SIDE, SIDE), patch=16, stride=8)


def test_a_stride_that_does_not_divide_the_image_still_covers_every_pixel():
    """A band nothing occludes scores zero, which reads exactly like a band that does not
    matter. The far edge is covered on purpose, and this is the shape that would expose it:
    50 is not 16 plus a multiple of 8, and neither is 37.
    """
    odd = np.random.default_rng(2).random((50, 37, 1))
    saliency = occlusion_map(
        lambda frames: frames.sum(axis=(1, 2, 3)), odd, patch=16, stride=8, replacement="zero"
    )
    assert saliency.shape == (50, 37)
    # Every pixel measured, so no exact zero from never having been touched. The scalar here
    # is the whole image's sum, so every patch costs something and a true zero cannot arise.
    assert (saliency != 0).all()


def test_two_readings_of_one_map_are_identical_because_ties_are_broken_the_same_way(image):
    """A map with plateaus has ties, and their order changes the curve. Fixing the order does
    not make it right, it makes two readings comparable - which is what `#484` asks for before
    any method is judged against another.
    """
    plateaus = np.zeros((SIDE, SIDE))
    plateaus[BOX] = 1.0
    plateaus[:8, :8] = 1.0

    first = deletion_curve(box_sum, image, plateaus, steps=SIDE, replacement="zero")
    second = deletion_curve(box_sum, image, plateaus, steps=SIDE, replacement="zero")
    assert first["auc"] == second["auc"]
    assert np.array_equal(first["values"], second["values"])


def test_similarity_reads_two_instruments_and_they_disagree_on_a_rescaling(perfect):
    """Why `map_similarity` returns two numbers rather than an average of them.

    A rank correlation is invariant to any monotone rescaling and a structural index is not,
    so a map squared agrees perfectly by one instrument and imperfectly by the other. An
    average would have hidden exactly that.
    """
    same = map_similarity(perfect, perfect)
    assert same["spearman"] == pytest.approx(1.0)
    assert same["ssim"] == pytest.approx(1.0)

    smooth = np.random.default_rng(3).random((SIDE, SIDE))
    rescaled = map_similarity(smooth, smooth**3)
    assert rescaled["spearman"] == pytest.approx(1.0)
    assert rescaled["ssim"] < 0.95

    unrelated = map_similarity(smooth, noise_map((SIDE, SIDE), seed=4))
    assert abs(unrelated["spearman"]) < 0.1


def test_the_pointing_game_reports_the_control_that_makes_a_hit_worth_reading(truth):
    """A target covering most of the frame makes a hit meaningless, and a boolean cannot say
    so - which is why `target_share` is in the record. The tolerance grows the target, so it
    makes a hit easier and the share is what shows the cost of asking for it.
    """
    just_outside = np.zeros((SIDE, SIDE))
    just_outside[23, 23] = 1.0

    strict = pointing_game(just_outside, truth)
    assert not strict["hit"]
    assert strict["target_share"] == pytest.approx(BOX_SHARE)

    generous = pointing_game(just_outside, truth, tolerance=2)
    assert generous["hit"]
    assert generous["target_share"] > strict["target_share"]


def test_what_is_refused_by_name(image, perfect, truth):
    """Each refusal is a decision rather than a guard, so each is asserted on its message."""
    with pytest.raises(ExplainError, match="describing the wrong pixels"):
        deletion_curve(box_sum, image, np.zeros((32, 32)))
    with pytest.raises(ExplainError, match="rplatypus#352"):
        deletion_curve(box_sum, image, np.zeros((SIDE, SIDE, 3)))
    with pytest.raises(ExplainError, match="must be one of blur, zero, mean"):
        deletion_curve(box_sum, image, perfect, replacement="grey")
    with pytest.raises(ExplainError, match="one number per image"):
        deletion_curve(lambda frames: np.zeros(len(frames) + 1), image, perfect)
    with pytest.raises(ExplainError, match="not finite"):
        deletion_curve(lambda frames: np.full(len(frames), np.nan), image, perfect)
    with pytest.raises(ExplainError, match="case to exclude, not to score"):
        pointing_game(perfect, np.zeros((SIDE, SIDE), dtype=bool))
    with pytest.raises(ExplainError, match="at least 1 pixel"):
        occlusion_map(box_sum, image, patch=0)

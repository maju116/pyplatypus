"""How a saliency map is scored, and the controls that can say the score is worthless.

**This module ships before any gradient method, and that order is the whole point.** XAI is
the most over-claimed area in this field: Adebayo et al. (2018) showed that several popular
methods produce convincing maps for a *randomly initialised* network, which makes them edge
detectors wearing an explanation's clothes. A map that looks plausible and means nothing is
exactly the failure this project keeps catching elsewhere - a test that cannot fail, a
docstring that describes a mechanism the code does not have - and the only defence that has
ever worked here is an instrument that can return a bad answer.

So: deletion and insertion curves say whether the ranking a map asserts is the ranking the
model's own answer depends on; the pointing game says whether the map's peak lands on the
thing; and `map_similarity` is what the two Adebayo controls are read with - randomise the
weights, or change what is being explained, and ask how much the map moved.

**The harness needs its own positive control or it measures nothing**, which is the one
sentence here that is not about saliency. A score that cannot separate a real method from a
degenerate one is a check calibrated loosely enough to admit the failure it was written to
prevent. `edge_magnitude` and `noise_map` are in this module's public surface for that
reason: they are the two maps that must score *worse* than a real method, and a reader who
cannot re-run that comparison has to take this module on trust.

**What replaces a removed pixel is a decision rather than a detail, and this project has
already paid for getting it wrong once.** `0.8.0a81` refused a letterboxed pad of `0.5` by
name because there is no value that is grey in every unit - for a CT in Hounsfield units the
midpoint of the stored range is bone. The same trap is sharper here: nuclei in light
microscopy are often *dark on a light field*, so zeroing a patch does not remove a nucleus,
it **draws one**, and a deletion curve measured that way reports the model reacting to a
feature the instrument invented. Hence `blur` as the default: it is the only one of the three
that cannot manufacture the thing it is removing.

**Nothing here normalises a curve across images, deliberately.** The scalar's scale is the
caller's - a summed logit over a region is not comparable between a 40-pixel nucleus and a
4,000-pixel one - so an area under a curve is a number about one image and one scalar, and
dividing by the unperturbed value in silence would make a comparison look available that is
not. Compare methods on one image; compare images only after deciding what the denominator
is.

`maju116/pyplatypus#484`, which `#162` is narrowed against.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import ndimage, stats
from skimage.metrics import structural_similarity

from pyplatypus.errors import PlatypusError

#: What may replace a pixel the curve has removed. `blur` first because it is the default,
#: and the order is the one `_baseline` dispatches on.
REPLACEMENTS = ("blur", "zero", "mean")

#: The standard deviation `blur` uses, in pixels. Large enough to destroy a nucleus-sized
#: structure on this package's own data - the median Data Science Bowl nucleus has an
#: equivalent side of 15.5 px - and small enough to leave the illumination behind.
BLUR_SIGMA = 8.0


class ExplainError(PlatypusError):
    kind = "explain_error"


#: A scalar function: given `(n, height, width, channels)`, return `(n,)`.
#:
#: This is the seam between a task and this module, and it is the caller's half. Every method
#: in this family explains a **scalar**, and which scalar is what the task decides - the
#: predicted class's logit for a classification, one class's logits summed over a chosen
#: region for a mask, one detection's objectness times its class score. A batch rather than
#: one image because a curve is a hundred forward passes and an occlusion map is a thousand.
Scalar = Callable[[np.ndarray], np.ndarray]


def _as_image(image: Any, *, name: str = "image") -> np.ndarray:
    """One image as `(height, width, channels)` float, or a refusal naming the shape."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3:
        raise ExplainError(
            f"`{name}` must be one image - (height, width) or (height, width, channels); "
            f"got shape {array.shape}. A batch is not one image, and this module scores a "
            "map against the image it was computed for."
        )
    if not np.isfinite(array).all():
        raise ExplainError(f"`{name}` holds values that are not finite")
    return array


def _as_map(saliency: Any, shape: tuple[int, int], *, name: str = "saliency") -> np.ndarray:
    """One saliency map, checked against the image's own grid."""
    array = np.asarray(saliency, dtype=np.float64)
    if array.ndim != 2:
        raise ExplainError(
            f"`{name}` must be one map with shape (height, width); got {array.shape}. A map "
            "per channel is a different question and this module does not average them for "
            "you - which channel mattered is `rplatypus#352`."
        )
    if array.shape != shape:
        raise ExplainError(
            f"`{name}` is {array.shape} and the image is {shape}. A map resized to fit is a "
            "map describing the wrong pixels, so this is refused rather than interpolated."
        )
    if not np.isfinite(array).all():
        raise ExplainError(f"`{name}` holds values that are not finite")
    return array


def _baseline(image: np.ndarray, replacement: str, *, sigma: float) -> np.ndarray:
    """What a removed pixel becomes. See this module's docstring for why `blur` leads."""
    if replacement not in REPLACEMENTS:
        raise ExplainError(
            f"`replacement` must be one of {', '.join(REPLACEMENTS)}; got {replacement!r}"
        )
    if replacement == "zero":
        return np.zeros_like(image)
    if replacement == "mean":
        return np.broadcast_to(image.mean(axis=(0, 1)), image.shape).copy()
    blurred = np.empty_like(image)
    for channel in range(image.shape[-1]):
        blurred[..., channel] = ndimage.gaussian_filter(image[..., channel], sigma=sigma)
    return blurred


def _ranking(saliency: np.ndarray) -> np.ndarray:
    """Pixel indices from most to least salient, with ties broken the same way every time.

    A stable sort rather than any sort, because a map with plateaus - occlusion at a stride
    produces them by construction - has ties whose order changes the curve. Fixing the order
    does not make it right, it makes it repeatable, and the size of what it fixes is a thing
    to MEASURE: two runs of one method on one image, which is what `#484` asks for.
    """
    return np.argsort(-saliency, axis=None, kind="stable")


def _area(values: np.ndarray, fractions: np.ndarray) -> float:
    """The trapezoid rule, by hand rather than through `np.trapezoid`.

    That name arrived in numpy **2.0** and this package declares `numpy>=1.24`, so the
    obvious call is green against a locked environment and fails against the floor the
    manifest itself promises - measured by the `floors (lowest-direct)` job on numpy
    1.24.4, where it is an `AttributeError` rather than a wrong number.

    `tests/test_measure.py` had already met this exact question and written the answer in
    a comment beside its own integration; this is that answer one module over. The
    arithmetic is three operations, it is exact for a piecewise-linear curve, and it
    carries no version question at all.
    """
    return float((0.5 * (values[:-1] + values[1:]) * np.diff(fractions)).sum())


def _curve(
    scalar: Scalar,
    image: np.ndarray,
    saliency: np.ndarray,
    *,
    insert: bool,
    steps: int,
    replacement: str,
    sigma: float,
    batch: int,
) -> dict[str, Any]:
    """One definition, two readers - `deletion_curve` and `insertion_curve`."""
    if steps < 1:
        raise ExplainError(f"`steps` must be at least 1; got {steps}")
    if batch < 1:
        raise ExplainError(f"`batch` must be at least 1; got {batch}")

    height, width = image.shape[:2]
    pixels = height * width
    order = _ranking(saliency)
    baseline = _baseline(image, replacement, sigma=sigma)

    counts = np.unique(np.linspace(0, pixels, steps + 1).round().astype(int))
    frames = np.empty((len(counts), *image.shape), dtype=image.dtype)
    for index, count in enumerate(counts):
        # `insert` starts from the baseline and puts the most salient pixels back; `delete`
        # starts from the image and takes them away. The same ranking either way, which is
        # what makes the two curves answer the same question from opposite ends.
        frame = (baseline if insert else image).copy()
        source = image if insert else baseline
        touched = order[:count]
        rows, columns = np.unravel_index(touched, (height, width))
        frame[rows, columns] = source[rows, columns]
        frames[index] = frame

    values = np.concatenate(
        [
            np.asarray(scalar(frames[start : start + batch]), dtype=np.float64).reshape(-1)
            for start in range(0, len(frames), batch)
        ]
    )
    if values.shape != (len(counts),):
        raise ExplainError(
            f"`scalar` returned {values.shape} for {len(counts)} images. It must answer one "
            "number per image, in the order it was given them."
        )
    if not np.isfinite(values).all():
        raise ExplainError("`scalar` returned a value that is not finite")

    fractions = counts / pixels
    return {
        "fractions": fractions,
        "values": values,
        "auc": _area(values, fractions),
        # **The figure that says the reading is worthless, and it is here because a
        # measurement caught this module's own default being blind.** A Gaussian blur
        # preserves the local mean, so against a scalar that is a sum or a mean it removes
        # nothing: measured on a 64x64 image whose scalar is the sum inside a known square,
        # `blur` gives a deletion area of 123.3 for a PERFECT map, 123.8 for noise and 124.8
        # for a Sobel, against an unperturbed 123.2 - three maps, one answer, no instrument.
        # With `zero` the same three read 3.9, 64.1 and 64.4 and the arithmetic closes. So
        # the span is reported beside the area: near zero against `unperturbed`, the
        # replacement did not take information away from THIS scalar and the area means
        # nothing, whatever it is.
        "span": float(values.max() - values.min()),
        "unperturbed": float(values[0] if not insert else values[-1]),
        "replacement": replacement,
        "sigma": float(sigma) if replacement == "blur" else None,
        "steps": int(len(counts) - 1),
        "pixels": int(pixels),
    }


def deletion_curve(
    scalar: Scalar,
    image: Any,
    saliency: Any,
    *,
    steps: int = 100,
    replacement: str = "blur",
    sigma: float = BLUR_SIGMA,
    batch: int = 16,
) -> dict[str, Any]:
    """Remove the pixels a map ranks highest, in order, and watch the scalar fall.

    A map that has found what the answer rests on makes this fall fast, so a **low** area
    under the curve is the good outcome - which is the opposite sign from `insertion_curve`
    and is why both are reported rather than one.

    Args:
        scalar: The quantity being explained. See `Scalar`: a batch in, one number each out.
        image: The image the map was computed for, `(height, width[, channels])`.
        saliency: One map on the image's own grid. Not resized, by refusal.
        steps: How many points on the curve. 100 is one percent of the pixels a step.
        replacement: `blur`, `zero` or `mean`. See this module's docstring before changing it.
        sigma: The blur's standard deviation in pixels, ignored by the other two.
        batch: How many perturbed images go to `scalar` at once.

    Returns:
        The fractions, the values, the area under them, `unperturbed`, `span`, and what the
        removal replaced the pixels with - because a curve without its replacement is not a
        reading. **Read `span` against `unperturbed` before the area**: a span near zero
        means this replacement took nothing away from this scalar, and then the area is a
        number about nothing.

    Raises:
        ExplainError: If the map and the image disagree, or `scalar` does not answer one
            finite number per image.
    """
    array = _as_image(image)
    return _curve(
        scalar,
        array,
        _as_map(saliency, array.shape[:2]),
        insert=False,
        steps=steps,
        replacement=replacement,
        sigma=sigma,
        batch=batch,
    )


def insertion_curve(
    scalar: Scalar,
    image: Any,
    saliency: Any,
    *,
    steps: int = 100,
    replacement: str = "blur",
    sigma: float = BLUR_SIGMA,
    batch: int = 16,
) -> dict[str, Any]:
    """Start from the replacement and put the highest-ranked pixels back, in order.

    The mirror of `deletion_curve` and not a restatement of it: deletion can be satisfied by
    a map that finds anything the model is brittle to, while insertion asks whether those
    same pixels are enough to **recover** the answer. A **high** area under the curve is the
    good outcome here.

    Args:
        scalar: As for `deletion_curve`.
        image: As for `deletion_curve`.
        saliency: As for `deletion_curve`.
        steps: As for `deletion_curve`.
        replacement: What the image starts as, rather than what it becomes.
        sigma: As for `deletion_curve`.
        batch: As for `deletion_curve`.

    Returns:
        The same record as `deletion_curve`.

    Raises:
        ExplainError: As for `deletion_curve`.
    """
    array = _as_image(image)
    return _curve(
        scalar,
        array,
        _as_map(saliency, array.shape[:2]),
        insert=True,
        steps=steps,
        replacement=replacement,
        sigma=sigma,
        batch=batch,
    )


def pointing_game(saliency: Any, truth: Any, *, tolerance: int = 0) -> dict[str, Any]:
    """Does the map's peak land inside the thing it is supposed to be explaining?

    **The literature's default tolerance of 15 pixels is meaningless on this package's own
    data and is therefore not the default here.** It was calibrated on natural images, where
    an object is a large fraction of the frame; the median Data Science Bowl nucleus has an
    equivalent side of 15.5 px, so a 15-pixel slack lets the peak sit entirely outside the
    object and still count. `tolerance` is here because somebody scoring a chest film has a
    different object size, and it defaults to asking the strict question.

    Args:
        saliency: One map.
        truth: A boolean mask of the object, on the map's grid.
        tolerance: How many pixels the mask may be grown by before the question is asked.

    Returns:
        Whether the peak is inside, where the peak was, and how much of the frame the target
        occupies - the last of which is the control: a target covering most of the image
        makes a hit worthless, and a reader cannot see that from a boolean.

    Raises:
        ExplainError: If the two grids disagree or the target is empty.
    """
    array = np.asarray(saliency, dtype=np.float64)
    if array.ndim != 2:
        raise ExplainError(f"`saliency` must be one map; got shape {array.shape}")
    target = np.asarray(truth).astype(bool)
    if target.shape != array.shape:
        raise ExplainError(
            f"`truth` is {target.shape} and `saliency` is {array.shape}. Different grids."
        )
    if not target.any():
        raise ExplainError(
            "`truth` is empty, so every map scores a miss and the reading says nothing "
            "about the map. An absent object is a case to exclude, not to score."
        )
    if tolerance < 0:
        raise ExplainError(f"`tolerance` must not be negative; got {tolerance}")
    if tolerance:
        target = ndimage.binary_dilation(target, iterations=tolerance)
    peak = np.unravel_index(int(np.argmax(array)), array.shape)
    return {
        "hit": bool(target[peak]),
        "peak": (int(peak[0]), int(peak[1])),
        "target_share": float(target.mean()),
        "tolerance": int(tolerance),
    }


def map_similarity(first: Any, second: Any) -> dict[str, float]:
    """How much two maps agree - the reading both Adebayo controls are taken with.

    Two instruments rather than one, which is this project's habit wherever a single number
    has been believed once too often: a rank correlation is blind to where the agreement is,
    and a structural index is blind to a monotone rescaling. A method whose map survives a
    weight randomisation will usually show it in both; one that shows it in only one is a
    reading to look at rather than to average.

    Args:
        first: One map.
        second: Another, on the same grid.

    Returns:
        `spearman` over the pixels and `ssim` over the maps, each rescaled to `[0, 1]`
        before the structural index because it is defined against a data range.

    Raises:
        ExplainError: If the grids disagree.
    """
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ExplainError(f"two maps on one grid are needed; got {a.shape} and {b.shape}")
    spearman = stats.spearmanr(a.ravel(), b.ravel()).statistic
    return {
        "spearman": float(spearman) if np.isfinite(spearman) else float("nan"),
        "ssim": float(structural_similarity(_unit(a), _unit(b), data_range=1.0)),
    }


def _unit(array: np.ndarray) -> np.ndarray:
    """A map on `[0, 1]`, flat where it is constant rather than divided by zero."""
    low, high = float(array.min()), float(array.max())
    if high <= low:
        return np.zeros_like(array)
    return (array - low) / (high - low)


def edge_magnitude(image: Any) -> np.ndarray:
    """A Sobel of the input - **a degenerate map, published so the harness can be checked.**

    No model is involved, so whatever this scores is what a saliency method scores by
    knowing nothing. It is the first of `#484`'s two controls: a method that cannot beat it
    on deletion and insertion has not been shown to explain anything, and a harness that
    cannot tell the two apart is not an instrument.

    Args:
        image: `(height, width[, channels])`.

    Returns:
        One map, the gradient magnitude summed over the channels.

    Raises:
        ExplainError: If the image is not one image.
    """
    array = _as_image(image)
    total = np.zeros(array.shape[:2], dtype=np.float64)
    for channel in range(array.shape[-1]):
        plane = array[..., channel]
        total += np.hypot(ndimage.sobel(plane, axis=0), ndimage.sobel(plane, axis=1))
    return total


def noise_map(shape: Sequence[int], *, seed: int) -> np.ndarray:
    """Uniform noise - **the other degenerate map, and the floor every method must clear.**

    Seeded rather than drawn freely, because a control whose value changes between two
    readings cannot be the thing two readings are compared against.

    Args:
        shape: `(height, width)`.
        seed: The generator's seed, required rather than defaulted.

    Returns:
        One map.

    Raises:
        ExplainError: If the shape is not two dimensions.
    """
    dimensions = tuple(int(value) for value in shape)
    if len(dimensions) != 2:
        raise ExplainError(f"`shape` must be (height, width); got {dimensions}")
    return np.random.default_rng(seed).random(dimensions)

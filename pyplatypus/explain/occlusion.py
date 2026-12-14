"""Occlusion: hide a patch, measure what the answer lost, move the patch.

**The yardstick, and the reason it is in the same release as the harness that scores it.**
`#484` says the scoring is accepted only once it ranks a real method above two degenerate
ones - a Sobel and uniform noise - and the only method that is *known* to be right without
being scored first is this one: it perturbs the input and reads the model's own answer, so
there is nothing in it to be wrong about except the cost. Every gradient method that follows
is checked against it rather than against a reading of its own picture.

It is also the method that **cannot fail either Adebayo control by construction**, which is
worth saying out loud because it is the reason this is not circular. Randomise the weights
and the answers change, so the map changes. Explain a different thing and the scalar is a
different function, so the map changes. A control a method cannot fail is no evidence about
that method - but it is exactly what makes it usable as the reference the others are judged
against.

**The cost is stated rather than discovered.** `occlusion_cost` is public for that reason: a
256x256 image at a 16-pixel patch and an 8-pixel stride is 961 forward passes, and a caller
who learns that after starting has already waited.

`maju116/pyplatypus#484`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pyplatypus.explain.score import (
    BLUR_SIGMA,
    ExplainError,
    Scalar,
    _as_image,
    _baseline,
)


def _positions(extent: int, patch: int, stride: int) -> list[int]:
    """Where a patch starts along one axis, with the far edge always covered.

    Without the last clause a patch whose stride does not divide the image leaves a band at
    the bottom and the right that is never occluded - and a region nothing occludes scores
    zero, which reads exactly like a region the answer does not depend on.
    """
    starts = list(range(0, max(extent - patch, 0) + 1, stride))
    last = max(extent - patch, 0)
    if starts[-1] != last:
        starts.append(last)
    return starts


def occlusion_cost(shape: tuple[int, int], *, patch: int = 16, stride: int = 8) -> int:
    """How many forward passes `occlusion_map` will take, before it takes them.

    Args:
        shape: `(height, width)` of the image.
        patch: The square side that gets hidden.
        stride: How far the patch moves.

    Returns:
        The number of positions, which is the number of forward passes plus one for the
        unperturbed reading.

    Raises:
        ExplainError: If the patch or the stride is not positive.
    """
    height, width = (int(value) for value in shape)
    _check(patch, stride)
    return len(_positions(height, patch, stride)) * len(_positions(width, patch, stride)) + 1


def _check(patch: int, stride: int) -> None:
    if patch < 1:
        raise ExplainError(f"`patch` must be at least 1 pixel; got {patch}")
    if stride < 1:
        raise ExplainError(f"`stride` must be at least 1 pixel; got {stride}")


def occlusion_map(
    scalar: Scalar,
    image: Any,
    *,
    patch: int = 16,
    stride: int = 8,
    replacement: str = "blur",
    sigma: float = BLUR_SIGMA,
    batch: int = 16,
) -> np.ndarray:
    """A saliency map from hiding patches and reading what the scalar lost.

    The value at a pixel is the **mean** drop over the patches that covered it, rather than
    the sum: with a stride below the patch size, a pixel in the middle of the image is
    covered more often than one at the corner, and a sum would read that as importance.

    Args:
        scalar: The quantity being explained. See `pyplatypus.explain.score.Scalar`.
        image: `(height, width[, channels])`.
        patch: The square side that gets hidden. The default is this package's own figure:
            a 16-pixel cell is what a U-Net bottleneck resolves at a 256-pixel input, so a
            coarser patch cannot separate one nucleus from its neighbour.
        stride: How far the patch moves. Below `patch` on purpose, so every pixel is covered
            by several patches and the map is not a grid of plateaus.
        replacement: What the hidden patch becomes - `blur`, `zero` or `mean`. See
            `pyplatypus.explain.score` for why zero is not neutral.
        sigma: The blur's standard deviation in pixels.
        batch: How many occluded images go to `scalar` at once.

    Returns:
        One map on the image's grid, positive where hiding a region cost the scalar most.
        Negative values are kept rather than clipped: a region whose removal makes the answer
        *stronger* is a real reading and clipping it would hide the evidence.

    Raises:
        ExplainError: If the arguments are not positive, or `scalar` does not answer one
            finite number per image.
    """
    array = _as_image(image)
    _check(patch, stride)
    height, width = array.shape[:2]
    baseline = _baseline(array, replacement, sigma=sigma)

    rows = _positions(height, patch, stride)
    columns = _positions(width, patch, stride)
    boxes = [(row, column) for row in rows for column in columns]

    unperturbed = _scalars(scalar, array[None], expected=1)[0]

    total = np.zeros((height, width), dtype=np.float64)
    covered = np.zeros((height, width), dtype=np.float64)
    for start in range(0, len(boxes), batch):
        chunk = boxes[start : start + batch]
        frames = np.empty((len(chunk), *array.shape), dtype=array.dtype)
        for index, (row, column) in enumerate(chunk):
            frame = array.copy()
            frame[row : row + patch, column : column + patch] = baseline[
                row : row + patch, column : column + patch
            ]
            frames[index] = frame
        values = _scalars(scalar, frames, expected=len(chunk))
        for (row, column), value in zip(chunk, values, strict=True):
            total[row : row + patch, column : column + patch] += unperturbed - value
            covered[row : row + patch, column : column + patch] += 1.0

    if not covered.all():
        # Cannot happen while `_positions` covers the far edge, and asserted rather than
        # trusted: a zero here is a band of the map that means "never measured" and looks
        # exactly like "the answer does not depend on this".
        raise ExplainError(
            f"{int((covered == 0).sum())} pixels were never covered by a patch, so part of "
            "this map would read as unimportant when it is only unmeasured"
        )
    return total / covered


def _scalars(scalar: Scalar, frames: np.ndarray, *, expected: int) -> np.ndarray:
    values = np.asarray(scalar(frames), dtype=np.float64).reshape(-1)
    if values.shape != (expected,):
        raise ExplainError(
            f"`scalar` returned {values.shape} for {expected} images. It must answer one "
            "number per image, in the order it was given them."
        )
    if not np.isfinite(values).all():
        raise ExplainError("`scalar` returned a value that is not finite")
    return values

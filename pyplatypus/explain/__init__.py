"""Explaining an answer, and the instrument that says whether an explanation is one.

The order in this package is deliberate and is `maju116/pyplatypus#484`'s whole argument:
**the scoring and the yardstick come before any gradient method.** What is here now is the
harness - deletion and insertion curves, the pointing game, the similarity the two Adebayo
controls are read with - plus occlusion, which is the method the others get measured
against because it is the only one that cannot be wrong about anything except its cost.

Every method in this family explains a **scalar**, and which scalar is what the task
decides. That is the seam, and it is the caller's half rather than this package's:

    classification   the predicted class's logit
    semantic         one class's logits summed over a chosen region
    instance         the object only exists after a non-differentiable decode - see
                     `maju116/pyplatypus#485`, which is a question rather than a default
    detection        one detection's objectness times its class score, box and all

`maju116/rplatypus#352`'s channel attribution is the sibling that needs none of this: it
perturbs the input and re-scores, so no map and no control apply to it.
"""

from pyplatypus.explain.occlusion import occlusion_cost, occlusion_map
from pyplatypus.explain.score import (
    BLUR_SIGMA,
    REPLACEMENTS,
    ExplainError,
    Scalar,
    deletion_curve,
    edge_magnitude,
    insertion_curve,
    map_similarity,
    noise_map,
    pointing_game,
)

__all__ = [
    "BLUR_SIGMA",
    "REPLACEMENTS",
    "ExplainError",
    "Scalar",
    "deletion_curve",
    "edge_magnitude",
    "insertion_curve",
    "map_similarity",
    "noise_map",
    "occlusion_cost",
    "occlusion_map",
    "pointing_game",
]

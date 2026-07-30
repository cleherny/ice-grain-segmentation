"""
Binary segmentation routines for the IceGrain package.
"""

from __future__ import annotations

import numpy as np

from skimage.filters import (
    threshold_li,
    threshold_otsu,
    threshold_triangle,
    threshold_yen,
)
from skimage.morphology import (
    binary_closing,
    binary_opening,
    disk,
    remove_small_holes,
    remove_small_objects,
)

from .config import SegmentationParameters

__all__ = [
    "segment",
    "threshold_li_image",
    "threshold_otsu_image",
    "threshold_triangle_image",
    "threshold_yen_image",
]


def threshold(
    image: np.ndarray,
    method: str,
) -> np.ndarray:

    method = method.lower()

    try:
        return THRESHOLD_METHODS[method](image)

    except KeyError:
        available = ", ".join(THRESHOLD_METHODS)
        raise ValueError(
            f"Unknown threshold method '{method}'.Available methods: {available}."
        )


def threshold_li_image(
    image: np.ndarray,
) -> np.ndarray:
    """Segment using Li thresholding."""
    return image > threshold_li(image)


def threshold_otsu_image(
    image: np.ndarray,
) -> np.ndarray:
    """Segment using Otsu thresholding."""
    return image > threshold_otsu(image)


def threshold_yen_image(
    image: np.ndarray,
) -> np.ndarray:
    """Segment using Yen thresholding."""
    return image > threshold_yen(image)


def threshold_triangle_image(
    image: np.ndarray,
) -> np.ndarray:
    """Segment using Triangle thresholding."""
    return image > threshold_triangle(image)


THRESHOLD_METHODS = {
    "li": threshold_li_image,
    "otsu": threshold_otsu_image,
    "yen": threshold_yen_image,
    "triangle": threshold_triangle_image,
}


def segment(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Compute a binary segmentation.

    Parameters
    ----------
    image
        Feature map.

    params
        Segmentation parameters.

    Returns
    -------
    np.ndarray
        Binary image.
    """

    binary = threshold(
        image,
        params.threshold_method,
    )

    if params.min_binary_size > 0:
        binary = remove_small_objects(
            binary,
            max_size=params.min_binary_size,
        )

    if params.fill_holes:
        binary = remove_small_holes(
            binary,
            max_size=params.min_hole_size,
        )

    if params.opening_radius > 0:
        binary = binary_opening(
            binary,
            footprint=disk(params.opening_radius),
        )

    if params.closing_radius > 0:
        binary = binary_closing(
            binary,
            footprint=disk(params.closing_radius),
        )

    return binary

    # binary = threshold(image, params.threshold_method)

    # binary = remove_small(binary, params.min_object_size)
    # binary = fill_holes(binary, params.fill_holes)
    # binary = opening(binary, params.opening_radius)
    # binary = closing(binary, params.closing_radius)

    # return binary

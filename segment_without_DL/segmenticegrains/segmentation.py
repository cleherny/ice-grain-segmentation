"""
Binary segmentation routines for the IceGrain package.
"""

from __future__ import annotations

import cv2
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

from skimage.util import img_as_ubyte

from configs.config import SegmentationParameters

__all__ = [
    "segment",
    "threshold_li_image",
    "threshold_otsu_image",
    "threshold_triangle_image",
    "threshold_yen_image",
    "threshold_adaptive_image",
    "threshold_manual_image",
]


def threshold(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:

    method = params.threshold_method.lower()

    try:
        return THRESHOLD_METHODS[method](image, params)

    except KeyError:
        available = ", ".join(THRESHOLD_METHODS)
        raise ValueError(
            f"Unknown threshold method '{method}'.Available methods: {available}."
        )


def threshold_li_image(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """Segment using Li thresholding."""
    return image > threshold_li(image)


def threshold_otsu_image(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """Segment using Otsu thresholding."""
    return image > threshold_otsu(image)


def threshold_yen_image(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """Segment using Yen thresholding."""
    return image > threshold_yen(image)


def threshold_triangle_image(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """Segment using Triangle thresholding."""
    return image > threshold_triangle(image)


def threshold_adaptive_image(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """Segment using Adaptive thresholding."""
    image = img_as_ubyte(image)

    method = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if params.adaptive_method == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )

    image = cv2.adaptiveThreshold(
        image,
        255,
        method,
        cv2.THRESH_BINARY,
        params.adaptive_block_size,
        params.adaptive_C,
    )

    return image.astype(bool)


def threshold_manual_image(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """Segment using Manual thresholding."""
    return image > params.manual_threshold


THRESHOLD_METHODS = {
    "li": threshold_li_image,
    "otsu": threshold_otsu_image,
    "yen": threshold_yen_image,
    "triangle": threshold_triangle_image,
    "adaptive": threshold_adaptive_image,
    "manual": threshold_manual_image,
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
        params,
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

    if params.invert_binary:
        binary = ~binary

    return binary

    # binary = threshold(image, params.threshold_method)

    # binary = remove_small(binary, params.min_object_size)
    # binary = fill_holes(binary, params.fill_holes)
    # binary = opening(binary, params.opening_radius)
    # binary = closing(binary, params.closing_radius)

    # return binary

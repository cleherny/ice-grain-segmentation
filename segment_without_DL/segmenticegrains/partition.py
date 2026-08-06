"""
Partition a binary mask into individual grains.
"""

from __future__ import annotations

import numpy as np

from scipy import ndimage as ndi

from skimage.filters import sobel, scharr
from skimage.segmentation import watershed, random_walker

from configs.config import SegmentationParameters


__all__ = ["partition"]


def _compute_relief(
    image: np.ndarray,
    binary: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Compute the watershed relief image.
    """

    method = params.relief_method.lower()

    if method == "sobel":
        return sobel(image)

    elif method == "scharr":
        return scharr(image)

    elif method == "distance":
        return -ndi.distance_transform_edt(binary)

    raise ValueError(
        f"Unknown relief method '{method}'. "
        "Available methods are: sobel, scharr, distance."
    )


def _watershed_partition(
    image: np.ndarray,
    binary: np.ndarray,
    markers: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Partition grains using a marker-controlled watershed.
    """

    relief = _compute_relief(
        image,
        binary,
        params,
    )

    return watershed(
        relief,
        markers,
        mask=binary,
        compactness=params.compactness,
        watershed_line=params.watershed_line,
    )


def _random_walker_partition(
    image: np.ndarray,
    binary: np.ndarray,
    markers: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Partition grains using the Random Walker algorithm.
    """

    rw_markers = markers.copy()

    # Pixels outside the mask are ignored.
    rw_markers[~binary] = -1

    return random_walker(
        image,
        rw_markers,
        beta=params.random_walker_beta,
    )


def partition(
    image: np.ndarray,
    binary: np.ndarray,
    markers: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Partition a binary mask into labeled grains.
    """

    method = params.partition_method.lower()

    if method == "watershed":
        return _watershed_partition(
            image,
            binary,
            markers,
            params,
        )

    elif method == "random_walker":
        return _random_walker_partition(
            image,
            binary,
            markers,
            params,
        )

    raise ValueError(
        f"Unknown partition method '{method}'. "
        "Available methods are: watershed, random_walker."
    )

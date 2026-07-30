"""
Marker generation for marker-controlled watershed.
"""

from __future__ import annotations

import numpy as np

from scipy import ndimage as ndi

from skimage.feature import peak_local_max
from skimage.morphology import h_maxima
from skimage.measure import label

from .config import SegmentationParameters

__all__ = [
    "distance_transform",
    "peak_local_max_markers",
    "h_maxima_markers",
    "generate_markers",
]


def distance_transform(
    binary: np.ndarray,
) -> np.ndarray:
    """
    Compute the Euclidean distance transform.
    """
    return ndi.distance_transform_edt(binary)


def peak_local_max_markers(
    distance: np.ndarray,
    min_distance: int,
) -> np.ndarray:
    """
    Generate watershed markers from local maxima.
    """

    coords = peak_local_max(
        distance,
        min_distance=min_distance,
        exclude_border=False,
    )

    markers = np.zeros(distance.shape, dtype=bool)
    markers[tuple(coords.T)] = True

    return label(markers)


def h_maxima_markers(
    distance: np.ndarray,
    h: float,
) -> np.ndarray:
    """
    Generate watershed markers using the h-maxima transform.
    """

    maxima = h_maxima(distance, h)

    return label(maxima)


def generate_markers(
    binary: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Generate watershed markers.
    """

    distance = distance_transform(binary)

    if params.h_maxima is None:
        return peak_local_max_markers(
            distance,
            params.peak_min_distance,
        )

    return h_maxima_markers(
        distance,
        params.h_maxima,
    )

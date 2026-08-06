"""
Feature extraction routines for the IceGrain package.
"""

from __future__ import annotations

import numpy as np

from skimage.filters import scharr, sobel, frangi

from configs.config import SegmentationParameters

__all__ = [
    "compute_intensity",
    "compute_gradient",
    "compute_sobel",
    "compute_frangi",
    "compute_feature_map",
]


def compute_intensity(
    image: np.ndarray,
) -> np.ndarray:
    """
    Return the image intensity.

    Parameters
    ----------
    image
        Input image.

    Returns
    -------
    np.ndarray
        Intensity image.
    """
    return image


def compute_gradient(
    image: np.ndarray,
) -> np.ndarray:
    """
    Compute the image gradient using the Scharr operator.

    Parameters
    ----------
    image
        Input image.

    Returns
    -------
    np.ndarray
        Gradient magnitude image.
    """
    return scharr(image)


def compute_sobel(
    image: np.ndarray,
) -> np.ndarray:
    """
    Compute the Sobel edge response.

    Parameters
    ----------
    image
        Input image.

    Returns
    -------
    np.ndarray
        Sobel response.
    """
    return sobel(image)


def compute_frangi(
    image: np.ndarray,
) -> np.ndarray:
    """
    Enhance ridge-like structures using the Frangi filter.

    Parameters
    ----------
    image
        Input image.

    Returns
    -------
    np.ndarray
        Frangi response.
    """
    return frangi(image)


FEATURE_METHODS = {
    "intensity": compute_intensity,
    "gradient": compute_gradient,
    "sobel": compute_sobel,
    "frangi": compute_frangi,
}


def compute_feature_map(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Compute the feature map used for segmentation.

    Parameters
    ----------
    image
        Preprocessed image.

    params
        Segmentation parameters.

    Returns
    -------
    np.ndarray
        Feature map.
    """

    method = params.feature_method.lower()

    try:
        return FEATURE_METHODS[method](image)

    except KeyError:
        available = ", ".join(FEATURE_METHODS.keys())
        raise ValueError(
            f"Unknown feature method '{method}'. Available methods: {available}."
        )

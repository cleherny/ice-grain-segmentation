"""
Preprocessing routines for the IceGrain package.
"""

from __future__ import annotations

import cv2
import numpy as np

from skimage import exposure
from skimage.filters import gaussian, median
from skimage.morphology import disk

from configs.config import SegmentationParameters

__all__ = ["median_filter", "gaussian_filter", "clahe", "preprocess"]


def median_filter(
    image: np.ndarray,
    radius: int | None,
) -> np.ndarray:
    """
    Apply a median filter.

    Parameters
    ----------
    image
        Input image.

    radius
        Radius of the disk-shaped footprint.

    Returns
    -------
    np.ndarray
        Filtered image.
    """

    if radius is None or radius <= 0:
        return image

    return median(
        image,
        footprint=disk(radius),
    )


def gaussian_filter(
    image: np.ndarray,
    sigma: float | None,
) -> np.ndarray:
    """
    Apply Gaussian smoothing.

    Parameters
    ----------
    image
        Input image.

    sigma
        Gaussian standard deviation.

    Returns
    -------
    np.ndarray
        Smoothed image.
    """

    if sigma is None or sigma <= 0:
        return image

    return gaussian(
        image,
        sigma=sigma,
        preserve_range=True,
    )


def clahe(
    image: np.ndarray,
    clip_limit: float | None,
    kernel_size: int | tuple[int, int] | None,
) -> np.ndarray:
    """
    Apply CLAHE contrast enhancement.

    Parameters
    ----------
    image
        Input image.

    clip_limit
        CLAHE clip limit.

    kernel_size
        CLAHE tile size.

    Returns
    -------
    np.ndarray
        Contrast-enhanced image.
    """

    if clip_limit is None or clip_limit <= 0:
        return image

    return exposure.equalize_adapthist(
        image,
        clip_limit=clip_limit,
        kernel_size=kernel_size,
    )


def preprocess(
    image: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Apply the preprocessing pipeline.

    Operations are applied in the following order:

    1. Median filtering
    2. Gaussian smoothing
    3. CLAHE contrast enhancement

    Parameters
    ----------
    image
        Input image.

    params
        Segmentation parameters.

    Returns
    -------
    np.ndarray
        Preprocessed image.
    """

    result = image.copy()

    if params.median_radius > 0:
        result = median_filter(
            result,
            params.median_radius,
        )

    if params.gaussian_sigma > 0:
        # image = gaussian(image)
        result = gaussian_filter(
            result,
            params.gaussian_sigma,
        )

    if params.clahe_clip > 0:
        result = clahe(
            result,
            params.clahe_clip,
            params.clahe_kernel,
        )

    if params.smooth:
        if params.smooth_method == "bilateral filter":
            # Bilateral filter smooths flat regions while keeping edges sharp.
            result = cv2.bilateralFilter(result, d=9, sigmaColor=75, sigmaSpace=75)
        elif params.smooth_method == "gaussian blur":
            ksize = int(6 * params.denoise_sigma + 1) | 1  # must be odd
            result = cv2.GaussianBlur(result, (ksize, ksize), params.denoise_sigma)

    return result

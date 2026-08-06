"""
Boundary refinement methods.
"""

from __future__ import annotations

import numpy as np

from scipy import ndimage as ndi

from skimage.segmentation import (
    active_contour,
    inverse_gaussian_gradient,
    morphological_chan_vese,
    morphological_geodesic_active_contour,
)
from skimage.measure import find_contours
from skimage.filters import sobel

from configs.config import SegmentationParameters


def _chan_vese(
    image: np.ndarray,
    mask: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Refine one binary mask using Morphological Chan-Vese.
    """

    return morphological_chan_vese(
        image,
        num_iter=params.boundary_iterations,
        init_level_set=mask,
        smoothing=params.boundary_smoothing,
    )


def _geodesic(
    image,
    mask,
    params,
):
    gimage = inverse_gaussian_gradient(
        image,
        alpha=100,
        sigma=2,
    )

    return morphological_geodesic_active_contour(
        gimage,
        num_iter=params.boundary_iterations,
        init_level_set=mask,
        smoothing=params.boundary_smoothing,
    )


def _active_contour(
    image,
    mask,
    params,
):

    contours = find_contours(mask.astype(float), 0.5)

    if not contours:
        return mask

    snake = max(contours, key=len)

    snake = active_contour(
        image,
        snake,
        alpha=params.snake_alpha,
        beta=params.snake_beta,
        gamma=params.snake_gamma,
    )

    refined = np.zeros_like(mask)

    rr = np.clip(
        snake[:, 0].astype(int),
        0,
        mask.shape[0] - 1,
    )

    cc = np.clip(
        snake[:, 1].astype(int),
        0,
        mask.shape[1] - 1,
    )

    refined[rr, cc] = True

    refined = ndi.binary_fill_holes(refined)

    return refined


def _edge_snap(
    image,
    mask,
    params,
):
    edges = sobel(image)

    threshold = np.percentile(
        edges,
        90,
    )

    edge_mask = edges > threshold

    snapped = ndi.binary_dilation(
        mask,
        iterations=1,
    )

    snapped &= ndi.binary_dilation(
        edge_mask,
        iterations=2,
    )

    snapped = ndi.binary_fill_holes(snapped)

    return snapped


BOUNDARY_METHODS = {
    "none": lambda image, mask, params: mask,
    "chan_vese": _chan_vese,
    "geodesic": _geodesic,
    "active_contour": _active_contour,
    "edge_snap": _edge_snap,
}


def _refine_grain(
    image,
    labels,
    label,
    params,
):

    mask = labels == label

    method = params.boundary_method.lower()

    try:
        return BOUNDARY_METHODS[method](
            image,
            mask,
            params,
        )

    except KeyError:
        available = ", ".join(BOUNDARY_METHODS)

        raise ValueError(
            f"Unknown boundary method '{method}'. Available methods: {available}"
        )


def refine_boundaries(
    image: np.ndarray,
    labels: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Refine all grain boundaries.

    Parameters
    ----------
    image
        Input image.

    labels
        Labeled image.

    params
        Segmentation parameters.

    Returns
    -------
    ndarray
        Refined labels.
    """

    if params.boundary_method.lower() == "none":
        return labels

    refined = np.zeros_like(labels)

    for label in np.unique(labels):
        if label == 0:
            continue

        mask = _refine_grain(
            image,
            labels,
            label,
            params,
        )

        refined[mask] = label

    return refined

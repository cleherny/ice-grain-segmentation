"""
Post-processing of labeled grain images.
"""

from __future__ import annotations

import numpy as np

from skimage.segmentation import clear_border
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects
from skimage.segmentation import relabel_sequential
from skimage.draw import disk, ellipse
from skimage.measure import regionprops
from skimage.morphology import convex_hull_image

from configs.config import SegmentationParameters


__all__ = [
    "remove_border_labels",
    "remove_small_labels",
    "relabel",
    "clean_labels",
]


def remove_border_labels(
    labels: np.ndarray,
) -> np.ndarray:
    """
    Remove grains touching the image border.
    """

    return clear_border(labels)


def remove_small_labels(
    labels: np.ndarray,
    min_size: int,
) -> np.ndarray:
    """
    Remove labeled grains smaller than min_size pixels.
    """

    return remove_small_objects(
        labels,
        min_size=min_size,
    )


def relabel(
    labels: np.ndarray,
) -> np.ndarray:
    """
    Relabel grains sequentially.

    Example
    -------
    0 2 5 8
    ↓
    0 1 2 3
    """

    labels, _, _ = relabel_sequential(labels)

    return labels


def _identity(labels: np.ndarray, params) -> np.ndarray:
    """Return labels unchanged."""
    return labels


def _circle_regularization(labels: np.ndarray, params) -> np.ndarray:
    """
    Replace each grain by an equivalent-area circle.
    """
    new_labels = np.zeros_like(labels)

    for region in regionprops(labels):
        radius = np.sqrt(region.area / np.pi)

        rr, cc = disk(
            region.centroid,
            radius,
            shape=labels.shape,
        )

        new_labels[rr, cc] = region.label

    return new_labels


def _ellipse_regularization(labels: np.ndarray, params) -> np.ndarray:
    """
    Replace each grain by its equivalent ellipse.
    """
    new_labels = np.zeros_like(labels)

    for region in regionprops(labels):
        rr, cc = ellipse(
            region.centroid[0],
            region.centroid[1],
            region.minor_axis_length / 2,
            region.major_axis_length / 2,
            rotation=-region.orientation,
            shape=labels.shape,
        )

        new_labels[rr, cc] = region.label

    return new_labels


def _convex_hull_regularization(labels: np.ndarray, params) -> np.ndarray:
    """
    Replace each grain by its convex hull.
    """
    new_labels = np.zeros_like(labels)

    for region in regionprops(labels):
        mask = labels == region.label
        mask = convex_hull_image(mask)

        new_labels[mask] = region.label

    return new_labels


def _adaptive_circle_regularization(labels: np.ndarray, params) -> np.ndarray:
    """
    Replace only sufficiently circular grains by disks.
    """

    new_labels = np.zeros_like(labels)

    threshold = params.regularization_circularity

    for region in regionprops(labels):
        if region.perimeter == 0:
            continue

        circularity = 4 * np.pi * region.area / region.perimeter**2

        if circularity >= threshold:
            radius = np.sqrt(region.area / np.pi)

            rr, cc = disk(
                region.centroid,
                radius,
                shape=labels.shape,
            )

            new_labels[rr, cc] = region.label

        else:
            new_labels[labels == region.label] = region.label

    return new_labels


REGULARIZATION_METHODS = {
    "none": _identity,
    "circle": _circle_regularization,
    "ellipse": _ellipse_regularization,
    "convex_hull": _convex_hull_regularization,
    "adaptive_circle": _adaptive_circle_regularization,
}


def regularize_labels(labels: np.ndarray, params) -> np.ndarray:
    """
    Regularize grain shapes.

    Parameters
    ----------
    labels : ndarray
        Labeled image.

    params : SegmentationParameters
        Segmentation parameters.

    Returns
    -------
    ndarray
        Regularized labels.
    """

    try:
        method = REGULARIZATION_METHODS[params.regularization_method]
    except KeyError:
        raise ValueError(
            f"Unknown regularization method: {params.regularization_method!r}"
        )

    return method(labels, params)


def clean_labels(
    labels: np.ndarray,
    params: SegmentationParameters,
) -> np.ndarray:
    """
    Clean a labeled grain image.
    """

    cleaned = labels.copy()

    if params.remove_border:
        cleaned = remove_border_labels(cleaned)

    if params.remove_small_objects:
        cleaned = remove_small_labels(
            cleaned,
            params.min_object_size,
        )

    if params.regularize:
        cleaned = regularize_labels(
            cleaned,
            params,
        )

    cleaned = relabel(cleaned)

    return cleaned

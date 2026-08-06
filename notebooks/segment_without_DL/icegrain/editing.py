"""
editing.py

Utilities for manual editing of labeled images.
"""

from __future__ import annotations

import numpy as np

from scipy import ndimage as ndi

import napari

from skimage.measure import label
from skimage.segmentation import relabel_sequential


# ---------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------


def select_label(
    labels: np.ndarray,
    x: int,
    y: int,
) -> int:
    """
    Return the label located at (x, y).
    """

    return int(labels[y, x])


# ---------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------


def delete_label(
    labels: np.ndarray,
    label_id: int,
) -> np.ndarray:
    """
    Delete one grain.
    """

    labels = labels.copy()
    labels[labels == label_id] = 0

    return labels


# ---------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------


def merge_labels(
    labels: np.ndarray,
    source: int,
    target: int,
) -> np.ndarray:
    """
    Merge one grain into another.
    """

    labels = labels.copy()
    labels[labels == source] = target

    return labels


# ---------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------


def split_label(
    labels: np.ndarray,
    label_id: int,
    cut_mask: np.ndarray,
) -> np.ndarray:
    """
    Split one grain using a user-drawn cut.

    Parameters
    ----------
    cut_mask
        Boolean image containing the drawn line.
    """

    labels = labels.copy()

    grain = labels == label_id

    grain[cut_mask] = False

    split = label(grain)

    split_labels = np.unique(split)

    next_label = labels.max() + 1

    for s in split_labels:
        if s == 0:
            continue

        labels[split == s] = next_label
        next_label += 1

    return labels


# ---------------------------------------------------------------------
# Draw
# ---------------------------------------------------------------------


def draw_label(
    labels: np.ndarray,
    brush_mask: np.ndarray,
    label_id: int,
) -> np.ndarray:
    """
    Paint pixels into one label.
    """

    labels = labels.copy()
    labels[brush_mask] = label_id

    return labels


# ---------------------------------------------------------------------
# Erase
# ---------------------------------------------------------------------


def erase_pixels(
    labels: np.ndarray,
    brush_mask: np.ndarray,
) -> np.ndarray:
    """
    Erase pixels.
    """

    labels = labels.copy()
    labels[brush_mask] = 0

    return labels


# ---------------------------------------------------------------------
# Grow
# ---------------------------------------------------------------------


def grow_label(
    labels: np.ndarray,
    label_id: int,
    iterations: int = 1,
) -> np.ndarray:
    """
    Dilate one grain.
    """

    labels = labels.copy()

    mask = labels == label_id

    mask = ndi.binary_dilation(
        mask,
        iterations=iterations,
    )

    labels[mask] = label_id

    return labels


# ---------------------------------------------------------------------
# Shrink
# ---------------------------------------------------------------------


def shrink_label(
    labels: np.ndarray,
    label_id: int,
    iterations: int = 1,
) -> np.ndarray:
    """
    Erode one grain.
    """

    labels = labels.copy()

    mask = labels == label_id

    mask = ndi.binary_erosion(
        mask,
        iterations=iterations,
    )

    labels[labels == label_id] = 0
    labels[mask] = label_id

    return labels


# ---------------------------------------------------------------------
# Fill holes
# ---------------------------------------------------------------------


def fill_label_holes(
    labels: np.ndarray,
    label_id: int,
) -> np.ndarray:
    """
    Fill holes inside one grain.
    """

    labels = labels.copy()

    mask = labels == label_id

    mask = ndi.binary_fill_holes(mask)

    labels[mask] = label_id

    return labels


# ---------------------------------------------------------------------
# Smooth
# ---------------------------------------------------------------------


def smooth_label(
    labels: np.ndarray,
    label_id: int,
    iterations: int = 1,
) -> np.ndarray:
    """
    Smooth one grain.
    """

    labels = labels.copy()

    mask = labels == label_id

    mask = ndi.binary_opening(mask)

    mask = ndi.binary_closing(mask)

    labels[labels == label_id] = 0
    labels[mask] = label_id

    return labels


# ---------------------------------------------------------------------
# Relabel
# ---------------------------------------------------------------------


def relabel(
    labels: np.ndarray,
) -> np.ndarray:
    """
    Renumber labels sequentially.
    """

    labels, _, _ = relabel_sequential(labels)

    return labels


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------


def validate_labels(
    labels: np.ndarray,
) -> dict:
    """
    Validate a label image.
    """

    report = {}

    ids = np.unique(labels)
    ids = ids[ids != 0]

    report["number_of_labels"] = len(ids)

    report["empty_labels"] = []

    report["labels_with_holes"] = []

    for label_id in ids:
        mask = labels == label_id

        if mask.sum() == 0:
            report["empty_labels"].append(label_id)

        if np.any(ndi.binary_fill_holes(mask) != mask):
            report["labels_with_holes"].append(label_id)

    return report


def edit_labels(image, labels):
    """
    Open an interactive Napari editor.
    """

    viewer = napari.Viewer()

    viewer.add_image(image, name="Image")

    viewer.add_labels(labels.copy(), name="Labels")

    napari.run()

    return viewer.layers["Labels"].data

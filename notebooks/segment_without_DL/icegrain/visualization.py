"""
Visualization utilities for the IceGrain package.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from skimage.color import label2rgb

from .results import ExperimentResults


def _default_cmap(image: np.ndarray) -> str | None:
    """Return a suitable colormap."""
    if image.ndim == 2:
        return "gray"
    return None


def show_image(
    image: np.ndarray,
    title: str = "",
    cmap: str | None = None,
    figsize: tuple[int, int] = (6, 6),
) -> None:
    """
    Display a single image.
    """
    if cmap is None:
        cmap = _default_cmap(image)

    fig, ax = plt.subplots(figsize=figsize)

    ax.imshow(image, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")

    plt.tight_layout()
    plt.show()


def show_images(
    images: list[np.ndarray],
    titles: list[str] | None = None,
    cmap: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> None:
    """
    Display multiple images in a single row.

    Parameters
    ----------
    images
        Images to display.

    titles
        Optional titles for each image.

    cmap
        Colormap to use for all images. If None, a suitable colormap is
        chosen automatically for each image.

    figsize
        Figure size. If None, a size is chosen automatically.
    """

    n = len(images)

    if titles is None:
        titles = [""] * n

    if len(titles) != n:
        raise ValueError("'titles' must have the same length as 'images'.")

    if figsize is None:
        figsize = (4 * n, 4)

    fig, axes = plt.subplots(1, n, figsize=figsize)

    if n == 1:
        axes = [axes]

    for ax, image, title in zip(axes, images, titles):
        current_cmap = cmap if cmap is not None else _default_cmap(image)

        ax.imshow(image, cmap=current_cmap)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def show_labels(
    labels: np.ndarray,
    title: str = "Labels",
    figsize: tuple[int, int] = (6, 6),
) -> None:
    """
    Display a labeled image.
    """
    colored = label2rgb(labels, bg_label=0)

    show_image(colored, title=title, figsize=figsize)


def show_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    alpha: float = 0.35,
    title: str = "Overlay",
    figsize: tuple[int, int] = (6, 6),
) -> None:
    """
    Overlay labels on the original image.
    """
    overlay = label2rgb(
        labels,
        image=image,
        bg_label=0,
        alpha=alpha,
    )

    show_image(overlay, title=title, figsize=figsize)


def show_workflow(results: ExperimentResults) -> None:
    """
    Display all available workflow stages.
    To be implemented once experiment.py is available.
    """
    raise NotImplementedError

    # workflow = [
    #     ("Original", results.image),
    #     ("Preprocessed", results.preprocessed),
    #     ("Feature map", results.feature_map),
    #     ("Binary", results.binary),
    #     ("Markers", results.markers),
    #     ("Relief", results.relief),
    #     ("Labels", results.labels),
    #     ("Cleaned labels", results.cleaned_labels),
    #     ("Overlay", results.overlay),
    # ]

    # images = []
    # titles = []

    # for title, image in workflow:
    #     if image is not None:
    #         images.append(image)
    #         titles.append(title)

    # show_images(images, titles, ncols=3, figsize=(12, 12))

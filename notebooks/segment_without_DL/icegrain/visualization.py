"""
Visualization utilities for the IceGrain package.
"""

from __future__ import annotations

from collections.abc import Sequence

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
    images: Sequence[np.ndarray],
    titles: Sequence[str] | None = None,
    cmap: str | Sequence[str | None] | None = "gray",
    color_bar: bool = False,
    color_bar_labels: Sequence[str] | None = None,
    scatter: Sequence[np.ndarray | None] | None = None,
    figsize: tuple[float, float] | None = None,
) -> None:
    """
    Display multiple images in a single row.

    Parameters
    ----------
    images
        Images to display.

    titles
        Titles for each image.

    cmap
        Colormap(s). Either:
        - None: choose automatically for each image
        - str: use the same colormap for all images
        - sequence: one colormap per image

    figsize
        Figure size.

    color_bar
        Display a colorbar for each image.
    """

    n = len(images)

    if titles is None:
        titles = [""] * n
    elif len(titles) != n:
        raise ValueError("'titles' must have the same length as 'images'.")

    if cmap is None:
        cmap = [_default_cmap(image) for image in images]

    elif isinstance(cmap, str):
        cmap = [cmap] * n

    if isinstance(color_bar, bool):
        color_bar = [color_bar] * n

    if color_bar_labels is None:
        color_bar_labels = [""] * n

    elif len(cmap) != n:
        raise ValueError("'cmap' must have the same length as 'images'.")

    if figsize is None:
        figsize = (4 * n, 4)

    if scatter is None:
        scatter = [None] * n
    elif len(scatter) != n:
        raise ValueError("'scatter' must have the same length as 'images'.")

    fig, axes = plt.subplots(
        1,
        n,
        figsize=figsize,
    )

    if n == 1:
        axes = [axes]

    for ax, image, title, current_cmap, points, show_cb, label_cb in zip(
        axes,
        images,
        titles,
        cmap,
        scatter,
        color_bar,
        color_bar_labels,
    ):
        im = ax.imshow(
            image,
            cmap=current_cmap,
        )

        if points is not None:
            ax.scatter(
                points[:, 1],  # x
                points[:, 0],  # y
                s=12,
                c="green",
                # marker="+",
            )

        if show_cb:
            fig.colorbar(
                im,
                ax=ax,
                label=label_cb,
                fraction=0.03,
                pad=0.04,
            )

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


def show_histogram(
    image: np.ndarray,
    title: str = "",
    figsize: tuple[int, int] = (6, 6),
) -> None:
    """
    Display an image histogram.
    """

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(image.ravel(), bins=256, color="steelblue", edgecolor="none")
    ax.set_xlabel("Pixel value")
    ax.set_ylabel("Count")
    ax.set_title(title)

    plt.tight_layout()
    plt.show()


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

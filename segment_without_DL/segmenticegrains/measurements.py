"""
Measurements on labeled images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from skimage.measure import regionprops

# from configs.config import SegmentationParameters
from .io import load_json, load_labels


def equivalent_diameter(area: float) -> float:
    """
    Compute the equivalent circular diameter.

    Parameters
    ----------
    area
        Grain area.

    Returns
    -------
    float
        Equivalent diameter.
    """
    return np.sqrt(4 * area / np.pi)


def circularity(area: float, perimeter: float) -> float:
    """
    Compute grain circularity.

    Parameters
    ----------
    area
        Grain area.

    perimeter
        Grain perimeter.

    Returns
    -------
    float
        Circularity.
    """
    if perimeter == 0:
        return np.nan

    return 4 * np.pi * area / perimeter**2


def aspect_ratio(
    major_axis: float,
    minor_axis: float,
) -> float:
    """
    Compute aspect ratio.
    """
    if minor_axis == 0:
        return np.nan

    return major_axis / minor_axis


def measure_labels(
    labels: np.ndarray,
    image: np.ndarray | None = None,
    pixel_size: float = 1.0,
) -> pd.DataFrame:
    """
    Measure all labeled grains.

    Parameters
    ----------
    labels
        Labeled image.

    pixel_size
        Pixel size.

    Returns
    -------
    DataFrame
        One row per grain.
    """

    records = []

    for region in regionprops(labels):
        # --------------------------------------------------------------
        # Pixel measurements
        # --------------------------------------------------------------

        area_px = region.area
        perimeter_px = region.perimeter
        major_px = region.axis_major_length
        minor_px = region.axis_minor_length
        diameter_px = equivalent_diameter(area_px)

        # --------------------------------------------------------------
        # Physical measurements
        # --------------------------------------------------------------

        area = area_px * pixel_size**2
        perimeter = perimeter_px * pixel_size
        major = major_px * pixel_size
        minor = minor_px * pixel_size
        diameter = diameter_px * pixel_size

        # --------------------------------------------------------------
        # Shape descriptors
        # --------------------------------------------------------------

        records.append(
            {
                # Identification
                "label": region.label,
                # Position
                "centroid_x_px": region.centroid[1],
                "centroid_y_px": region.centroid[0],
                "centroid_x": region.centroid[1] * pixel_size,
                "centroid_y": region.centroid[0] * pixel_size,
                # Area
                "area_px": area_px,
                "area": area,
                # Perimeter
                "perimeter_px": perimeter_px,
                "perimeter": perimeter,
                # Equivalent diameter
                "equivalent_diameter_px": diameter_px,
                "equivalent_diameter": diameter,
                # Axes
                "major_axis_px": major_px,
                "minor_axis_px": minor_px,
                "major_axis": major,
                "minor_axis": minor,
                # Shape
                "aspect_ratio": aspect_ratio(
                    major_px,
                    minor_px,
                ),
                "orientation": np.degrees(region.orientation),
                "eccentricity": region.eccentricity,
                "solidity": region.solidity,
                "extent": region.extent,
                "convex_area_px": region.area_convex,
                "convex_area": region.area_convex * pixel_size**2,
                "circularity": circularity(
                    area,
                    perimeter,
                ),
            }
        )

    table = pd.DataFrame(records)

    return table


def measure_experiment(
    results_dir: str | Path,
) -> pd.DataFrame:
    """
    Measure one segmented experiment.

    Parameters
    ----------
    results_dir
        Folder containing the segmentation results.

    Returns
    -------
    pandas.DataFrame
        Grain measurements.
    """

    results_dir = Path(results_dir)

    labels = load_labels(results_dir / "cleaned_labels.tif")

    params = load_json(results_dir / "parameters.json")

    table = measure_labels(
        labels,
        pixel_size=params["pixel_size"],
    )

    table.to_csv(
        results_dir / "measurements.csv",
        index=False,
    )

    return table

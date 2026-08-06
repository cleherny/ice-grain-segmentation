"""
Input/output utilities for the IceGrain package.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import asdict, is_dataclass
import json

import numpy as np
import pandas as pd
from tifffile import imread, imwrite
from skimage import io
from skimage.color import rgb2gray
from skimage.util import img_as_float
from matplotlib.figure import Figure

__all__ = [
    "load_image",
    "save_image",
    "save_labels",
    "save_json",
    "save_dataframe",
    "save_results",
]


def load_image(path: str | Path, as_gray: bool = True) -> np.ndarray:
    """
    Load an image from disk.

    Parameters
    ----------
    path : str or Path
        Path to the image.

    as_gray
        Convert RGB images to grayscale.

    Returns
    -------
    np.ndarray
        Floating-point image.
    """
    # path = Path(path)
    image = io.imread(path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    # Convert RGB/RGBA to grayscale
    if as_gray and image.ndim == 3:
        image = rgb2gray(image)

    # Standardize to floating point in [0, 1]
    image = img_as_float(image)

    return image


def load_labels(path: str | Path) -> np.ndarray:
    """
    Load a labeled image.

    Parameters
    ----------
    path
        Path to the label image.

    Returns
    -------
    ndarray
        Labeled image.
    """
    path = Path(path)

    labels = io.imread(path)

    return labels.astype(np.int32)


def load_json(path: str | Path) -> dict:
    """
    Load a JSON file.

    Parameters
    ----------
    path
        Path to the JSON file.

    Returns
    -------
    dict
        JSON content.
    """
    path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_measurements(
    path: str | Path,
) -> pd.DataFrame:
    """
    Load one measurement table.
    """
    return pd.read_csv(path)


def load_sample(
    sample_dir: str | Path,
) -> pd.DataFrame:
    """
    Merge all measurements.csv files from one sample.
    """

    sample_dir = Path(sample_dir)

    tables = []

    for csv_file in sorted(sample_dir.rglob("measurements.csv")):
        table = pd.read_csv(csv_file)

        table["image"] = csv_file.parent.name
        table["sample"] = sample_dir.name

        tables.append(table)

    if not tables:
        raise FileNotFoundError(f"No measurements.csv found in {sample_dir}")

    return pd.concat(
        tables,
        ignore_index=True,
    )


def load_dataset(
    results_dir: str | Path,
) -> pd.DataFrame:
    """
    Merge all samples into one dataset.
    """

    results_dir = Path(results_dir)

    tables = []

    for sample_dir in sorted(results_dir.iterdir()):
        if not sample_dir.is_dir():
            continue

        try:
            tables.append(load_sample(sample_dir))

        except FileNotFoundError:
            continue

    if not tables:
        raise FileNotFoundError("No measurements.csv found.")

    return pd.concat(
        tables,
        ignore_index=True,
    )


def save_image(image: np.ndarray, path: str | Path) -> None:
    """
    Save an image to disk.

    Parameters
    ----------
    image : ndarray
        Image to save.
    path : str or Path
        Output filename.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    io.imsave(path, image)


def save_labels(
    labels: np.ndarray,
    path: str | Path,
) -> None:
    """
    Save a labeled image.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    save_image(labels.astype(np.int32), path)


def save_json(data: dict, path: str | Path) -> None:
    """
    Save a dictionary as JSON.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if is_dataclass(data):
        data = asdict(data)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def save_dataframe(
    dataframe: pd.DataFrame,
    path: str | Path,
) -> None:
    """
    Save a dataframe as CSV.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(path, index=False)


def save_measurements(
    table: pd.DataFrame,
    path: str | Path,
) -> None:
    """
    Save grain measurements to a CSV file.

    Parameters
    ----------
    table
        Measurement table.

    path
        Output filename.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    table.to_csv(
        path,
        index=False,
    )


def save_results(
    results,
    output_dir: str | Path,
) -> None:
    """
    Save intermediate processing results.

    Arrays are written as TIFF images.
    DataFrames as CSV.
    Dataclasses as JSON.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_image(output_dir / "image.tif", results.image)
    save_image(output_dir / "preprocessed.tif", results.preprocessed)
    save_image(output_dir / "feature_map.tif", results.feature_map)
    save_image(output_dir / "binary.tif", results.binary)
    save_labels(output_dir / "markers.tif", results.markers)
    save_labels(output_dir / "labels.tif", results.labels)
    save_labels(output_dir / "clean_labels.tif", results.clean_labels)
    save_json(output_dir / "parameters.json", results.parameters)


def save_figure(
    figure: Figure,
    path: str | Path,
    dpi: int = 300,
) -> None:
    """
    Save a matplotlib figure.

    Parameters
    ----------
    figure
        Figure to save.

    path
        Output filename.

    dpi
        Figure resolution.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
    )


def ensure_directory(path: str | Path) -> Path:
    """
    Ensure that a directory exists.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    Path
        Directory path.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_information(image: np.ndarray) -> dict:
    """
    Return basic image information.

    Parameters
    ----------
    image : ndarray

    Returns
    -------
    dict
    """
    return {
        "shape": image.shape,
        "dtype": str(image.dtype),
        "ndim": image.ndim,
        "channels": 1 if image.ndim == 2 else image.shape[-1],
        "min": float(np.min(image)),
        "max": float(np.max(image)),
        "mean": float(np.mean(image)),
    }

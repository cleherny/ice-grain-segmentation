"""
Result containers for the IceGrain package.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class ExperimentResults:
    """
    Store all intermediate and final results of a segmentation experiment.
    """

    # Original data
    image: np.ndarray | None = None

    # Processing steps
    preprocessed: np.ndarray | None = None
    feature_map: np.ndarray | None = None
    binary: np.ndarray | None = None
    markers: np.ndarray | None = None
    relief: np.ndarray | None = None

    # Segmentation
    labels: np.ndarray | None = None
    cleaned_labels: np.ndarray | None = None

    # Visualization
    overlay: np.ndarray | None = None

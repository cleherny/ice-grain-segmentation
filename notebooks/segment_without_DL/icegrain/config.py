"""
Configuration objects for the IceGrain package.
"""

from pathlib import Path
from dataclasses import dataclass


@dataclass
class SegmentationParameters:
    """
    Parameters controlling the complete ice-grain segmentation workflow.
    """

    # ------------------------------------------------------------------
    # Image metadata
    # ------------------------------------------------------------------
    image_path: str = Path("../../../examples/bern/SPIPAB_sample.jpg")
    pixel_size: float = 10.0  # µm/pixel

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    median_radius: int = 2
    gaussian_sigma: float = 1.0

    # Optional contrast enhancement
    clahe_clip: float = 0.01
    clahe_kernel: tuple[int, int] | None = None

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    feature_method: str = "intensity"  # "intensity", "gradient", "sobel", "frangi"

    # ------------------------------------------------------------------
    # Binary segmentation
    # ------------------------------------------------------------------
    threshold_method: str = "li"  # "li", "otsu", "yen", "triangle"

    # Binary mask cleanup
    min_binary_size: int = 20
    fill_holes: bool = True
    min_hole_size: int = 20

    opening_radius: int = 0
    closing_radius: int = 0

    # ------------------------------------------------------------------
    # Marker generation
    # ------------------------------------------------------------------
    peak_min_distance: int = 10
    h_maxima: float | None = None

    # ------------------------------------------------------------------
    # Grain segmentation
    # ------------------------------------------------------------------
    partition_method: str = "watershed"
    relief_method: str = "sobel"  # "sobel", "gradient", "distance"
    random_walker_beta: float = 130.0
    compactness: float = 0.0
    watershed_line: bool = False

    # ------------------------------------------------------------------
    # Label post-processing
    # ------------------------------------------------------------------
    min_object_size: int = 20
    min_label_size: int = 20
    remove_border: bool = False
    remove_small_objects: bool = True

    regularize: bool = True
    regularization_method: str = "adaptive_circle"  # "pixel", "circle", "ellipse", "convex_hull", "adaptive_circle"
    regularization_circularity: float = 0.85

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    save_intermediate: bool = False

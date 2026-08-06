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
    image_path: str = Path("../../examples/bern/SPIPAB_sample.jpg")
    pixel_size: float = 10.0  # µm/pixel
    sample_name: str = "sample02"
    image_name: str = "image01"

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    median_radius: int = 2
    gaussian_sigma: float = 1.0
    # Optional contrast enhancement
    clahe_clip: float = 0.01
    clahe_kernel: tuple[int, int] | None = None
    # Optional smooth
    smooth: bool = False
    smooth_method: str = "gaussian blur"  # "gaussian blur", "bilateral filter"
    denoise_sigma: float = 2.0

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    feature_method: str = "intensity"  # "intensity", "gradient", "sobel", "frangi"

    # ------------------------------------------------------------------
    # Binary segmentation
    # ------------------------------------------------------------------
    threshold_method: str = (
        "li"  # "li", "otsu", "yen", "triangle", "adaptive", "manual"
    )

    # manual
    manual_threshold: float = 0.5  # [0,1]

    # adaptive
    adaptive_block_size: int = 51  # odd integer
    adaptive_C: float = 2
    adaptive_method: str = "gaussian"

    # Binary mask cleanup
    min_binary_size: int = 20
    fill_holes: bool = True
    min_hole_size: int = 20

    opening_radius: int = 10
    closing_radius: int = 10

    invert_binary: bool = False

    # ------------------------------------------------------------------
    # Marker generation
    # ------------------------------------------------------------------
    peak_min_distance: int = 4
    h_maxima: float | None = None

    # ------------------------------------------------------------------
    # Grain segmentation
    # ------------------------------------------------------------------
    partition_method: str = "watershed"  # "watershed", "radom_walker"
    relief_method: str = "sobel"  # "sobel", "gradient", "distance"
    random_walker_beta: float = 130.0
    compactness: float = 0.0
    watershed_line: bool = False

    # ------------------------------------------------------------------
    # Boundary refinement
    # ------------------------------------------------------------------
    boundary_method: str = "active_contour"  # "none", "chan_vese", "geodesic", "active_contour", "edge_snap"
    boundary_iterations: int = 30
    boundary_smoothing: int = 2
    snake_alpha: float = 0.01
    snake_beta: float = 1.0
    snake_gamma: float = 0.001

    # ------------------------------------------------------------------
    # Label post-processing
    # ------------------------------------------------------------------
    min_object_size: int = 10
    min_label_size: int = 10
    remove_border: bool = False
    remove_small_objects: bool = True

    regularize: bool = True
    regularization_method: str = "adaptive_circle"  # "pixel", "circle", "ellipse", "convex_hull", "adaptive_circle"
    regularization_circularity: float = 0.85

    # ------------------------------------------------------------------
    # Manual edition of the labels
    # ------------------------------------------------------------------
    manual_edit = True
    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    save_intermediate: bool = False

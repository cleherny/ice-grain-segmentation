"""
IceGrain

A package for segmentation and analysis of ice grains.
"""

__version__ = "0.1.0"

# Configuration
from configs.config import SegmentationParameters

# I/O
from .io import (
    load_image,
    image_information,
    save_image,
    load_labels,
    save_labels,
    load_json,
    save_json,
    load_measurements,
    save_measurements,
    load_sample,
    load_dataset,
    save_figure,
    save_results,
)


# Preprocessing
from .preprocessing import preprocess

# Features
from .features import compute_feature_map

# Segmentation
from .segmentation import segment

# Marker generation
from .markers import generate_markers

# Partitioning
from .partition import partition

# Boundary refinement
from .boundary import refine_boundaries

# Label processing
from .label_processing import (
    clean_labels,
    process_labels,
    regularize_labels,
)

# Interactive editing
from .editing import edit_labels

# Measurements
from .measurements import (
    measure_labels,
    summary_statistics,
)

# Statistics
from .statistics import (
    grain_measurement_distribution,
    boxplot,
)

# Visualization
from .visualization import (
    show_image,
    show_images,
    show_labels,
    show_overlay,
    show_histogram,
)


__all__ = [
    "SegmentationParameters",
    "load_image",
    "save_image",
    "load_labels",
    "save_labels",
    "load_json",
    "save_json",
    "load_measurements",
    "save_measurements",
    "load_sample",
    "load_dataset",
    "save_figure",
    "save_results",
    "image_information",
    "show_labels",
    "show_overlay",
    "show_histogram",
    "save_results",
    "preprocess",
    "compute_feature_map",
    "segment",
    "generate_markers",
    "partition",
    "refine_boundaries",
    "process_labels",
    "regularize_labels",
    "edit_labels",
    "measure_labels",
    "summary_statistics",
    "grain_measurement_distribution",
    "boxplot",
    "show_image",
    "show_images",
]

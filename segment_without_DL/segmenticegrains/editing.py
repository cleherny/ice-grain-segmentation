import napari
import numpy as np

from qtpy.QtWidgets import QApplication

from skimage.draw import polygon
from skimage.measure import (
    find_contours,
    approximate_polygon,
)

from magicgui.widgets import (
    Container,
    PushButton,
)

# -----------------------------------------------------------------------------
# Delete
# -----------------------------------------------------------------------------

# =============================================================================
# Utilities
# =============================================================================

from qtpy.QtWidgets import QApplication


def wait_until_closed(viewer):
    """
    Wait until the Napari viewer is closed.

    This implementation works reliably inside Jupyter notebooks.
    """

    while viewer.window._qt_window.isVisible():
        QApplication.processEvents()


def save_history(history, labels):
    """
    Save the current label image for Undo.

    Parameters
    ----------
    history : list
        Undo stack.

    labels : ndarray
        Current label image.
    """

    history.append(labels.copy())


def undo(labels_layer, history):
    """
    Restore the previous label image.

    Parameters
    ----------
    labels_layer : napari.layers.Labels

    history : list
        Undo stack.
    """

    if len(history) == 0:
        return

    labels_layer.data = history.pop()

    labels_layer.refresh()


def delete_label(labels: np.ndarray, label: int) -> np.ndarray:
    """
    Delete one label.

    Parameters
    ----------
    labels : ndarray
        Label image.

    label : int
        Label ID to delete.

    Returns
    -------
    ndarray
        Updated labels.
    """

    labels = labels.copy()
    labels[labels == label] = 0

    return labels


# -----------------------------------------------------------------------------
# Merge
# -----------------------------------------------------------------------------


def merge_labels(
    labels: np.ndarray,
    source: int,
    target: int,
) -> np.ndarray:
    """
    Merge one label into another.

    Parameters
    ----------
    source : int
        Label to remove.

    target : int
        Label to keep.
    """

    labels = labels.copy()

    labels[labels == source] = target

    return labels


# -----------------------------------------------------------------------------
# Add new polygons
# -----------------------------------------------------------------------------


def commit_new_polygons(
    labels: np.ndarray,
    polygons: list,
) -> np.ndarray:
    """
    Convert polygons into new labels.
    """

    labels = labels.copy()

    next_label = labels.max() + 1

    for vertices in polygons:
        rr, cc = polygon(
            vertices[:, 0],
            vertices[:, 1],
            shape=labels.shape,
        )

        labels[rr, cc] = next_label

        next_label += 1

    return labels


# -----------------------------------------------------------------------------
# Label -> polygon
# -----------------------------------------------------------------------------


def label_to_polygon(
    labels: np.ndarray,
    label: int,
    tolerance: float = 2,
):
    """
    Convert one label into a simplified polygon.
    """

    mask = labels == label

    contours = find_contours(
        mask.astype(float),
        level=0.5,
    )

    if len(contours) == 0:
        return None

    contour = max(
        contours,
        key=len,
    )

    contour = approximate_polygon(
        contour,
        tolerance=tolerance,
    )

    return contour


# -----------------------------------------------------------------------------
# Polygon -> mask
# -----------------------------------------------------------------------------


def polygon_to_mask(
    vertices: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """
    Convert polygon vertices into a binary mask.
    """

    rr, cc = polygon(
        vertices[:, 0],
        vertices[:, 1],
        shape,
    )

    mask = np.zeros(
        shape,
        dtype=bool,
    )

    mask[rr, cc] = True

    return mask


# -----------------------------------------------------------------------------
# Replace one label
# -----------------------------------------------------------------------------


def replace_label(
    labels: np.ndarray,
    label: int,
    vertices: np.ndarray,
) -> np.ndarray:
    """
    Replace one label with an edited polygon.
    """

    labels = labels.copy()

    labels[labels == label] = 0

    mask = polygon_to_mask(
        vertices,
        labels.shape,
    )

    labels[mask] = label

    return labels


# -----------------------------------------------------------------------------
# Future editing operations
# -----------------------------------------------------------------------------


def split_label(labels, label):
    """Split one label into two."""
    raise NotImplementedError


def regularize_label(labels, label, method="adaptive_circle"):
    """Regularize one label."""
    raise NotImplementedError


def smooth_label(labels, label):
    """Smooth one label."""
    raise NotImplementedError


def refine_label(labels, image, label):
    """Refine one label boundary."""
    raise NotImplementedError


# =============================================================================
# GUI
# =============================================================================


def edit_labels(
    image: np.ndarray,
    labels: np.ndarray,
    title: str = "IceGrain",
) -> np.ndarray:
    """
    Interactive Napari editor.

    Parameters
    ----------
    image : ndarray
        Grayscale image.

    labels : ndarray
        Label image.

    Returns
    -------
    ndarray
        Edited labels.
    """

    # -------------------------------------------------------------------------
    # Undo history
    # -------------------------------------------------------------------------

    history = []

    # -------------------------------------------------------------------------
    # Viewer
    # -------------------------------------------------------------------------

    viewer = napari.Viewer(
        title=title,
    )

    # -------------------------------------------------------------------------
    # Image
    # -------------------------------------------------------------------------

    viewer.add_image(
        image,
        name="Image",
        colormap="gray",
    )

    # -------------------------------------------------------------------------
    # Labels (main segmentation)
    # -------------------------------------------------------------------------

    labels_layer = viewer.add_labels(
        labels.copy(),
        name="Labels",
    )

    # -------------------------------------------------------------------------
    # Temporary polygon layer
    # Used for:
    #   - adding new grains
    #   - editing one selected grain
    # -------------------------------------------------------------------------

    shape_layer = viewer.add_shapes(
        name="Shapes",
        shape_type="polygon",
        edge_color="yellow",
        face_color="transparent",
        edge_width=2,
    )

    # -------------------------------------------------------------------------
    # Buttons
    # -------------------------------------------------------------------------

    undo_button = PushButton(
        text="↶ Undo",
    )

    delete_button = PushButton(
        text="🗑 Delete",
    )

    add_button = PushButton(
        text="➕ Add grain",
    )

    commit_button = PushButton(
        text="✓ Commit polygons",
    )

    edit_button = PushButton(
        text="✏ Edit vertices",
    )

    apply_button = PushButton(
        text="✓ Apply polygon",
    )

    # -------------------------------------------------------------------------
    # Control panel
    # -------------------------------------------------------------------------

    panel = Container(
        widgets=[
            undo_button,
            delete_button,
            add_button,
            commit_button,
            edit_button,
            apply_button,
        ]
    )

    viewer.window.add_dock_widget(
        panel,
        area="right",
        name="IceGrain",
    )

    # -------------------------------------------------------------------------
    # Part 4:
    # Button callbacks will be added here.
    # -------------------------------------------------------------------------
    # =============================================================================
    # Callbacks
    # =============================================================================

    # -------------------------------------------------------------------------
    # Undo
    # -------------------------------------------------------------------------

    @undo_button.changed.connect
    def _undo(event=None):

        undo(
            labels_layer,
            history,
        )

    # -------------------------------------------------------------------------
    # Delete selected grain
    # -------------------------------------------------------------------------

    @delete_button.changed.connect
    def _delete(event=None):

        label = labels_layer.selected_label

        if label == 0:
            return

        save_history(
            history,
            labels_layer.data,
        )

        labels_layer.data = delete_label(
            labels_layer.data,
            label,
        )

    # -------------------------------------------------------------------------
    # Add new grain(s)
    # -------------------------------------------------------------------------

    @add_button.changed.connect
    def _add(event=None):

        shape_layer.data = []

        viewer.layers.selection.active = shape_layer

        shape_layer.mode = "add_polygon"

        print("Draw one or more polygons.\nClick 'Commit polygons' when finished.")

    # -------------------------------------------------------------------------
    # Commit new polygons
    # -------------------------------------------------------------------------

    @commit_button.changed.connect
    def _commit(event=None):

        if len(shape_layer.data) == 0:
            return

        save_history(
            history,
            labels_layer.data,
        )

        labels_layer.data = commit_new_polygons(
            labels_layer.data,
            shape_layer.data,
        )

        shape_layer.data = []

        viewer.layers.selection.active = labels_layer

        print("New grain(s) added.")

    # -------------------------------------------------------------------------
    # Edit vertices
    # -------------------------------------------------------------------------

    @edit_button.changed.connect
    def _edit(event=None):

        label = labels_layer.selected_label

        if label == 0:
            return

        vertices = label_to_polygon(
            labels_layer.data,
            label,
        )

        if vertices is None:
            return

        shape_layer.data = [vertices]

        viewer.layers.selection.active = shape_layer

        shape_layer.mode = "select"

        print("Move the vertices.\nClick 'Apply polygon' when finished.")

    # -------------------------------------------------------------------------
    # Apply edited polygon
    # -------------------------------------------------------------------------

    @apply_button.changed.connect
    def _apply(event=None):

        label = labels_layer.selected_label

        if label == 0:
            return

        if len(shape_layer.data) == 0:
            return

        save_history(
            history,
            labels_layer.data,
        )

        labels_layer.data = replace_label(
            labels_layer.data,
            label,
            np.asarray(shape_layer.data[0]),
        )

        shape_layer.data = []

        viewer.layers.selection.active = labels_layer

        print(f"Label {label} updated.")

    # -------------------------------------------------------------------------
    # Part 5:
    # Close viewer and return labels.
    # -------------------------------------------------------------------------

    viewer.show()

    wait_until_closed(viewer)

    return labels_layer.data.copy()

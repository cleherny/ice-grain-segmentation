"""
Statistical analysis and visualization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def histogram(
    table: pd.DataFrame,
    measurement: str = "equivalent_diameter",
    bins: int = 30,
    density: bool = False,
    ax=None,
):
    """
    Plot a histogram of one grain measurement.
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    values = table[measurement].dropna()

    ax.hist(
        values,
        bins=bins,
        density=density,
        edgecolor="black",
        alpha=0.6,
    )

    # ax.set_xlabel("Cumulative (%)")
    # ax.set_xlabel(measurement.replace("_", " ").title())
    # ax.set_ylabel("Frequency")

    return fig, ax


def cumulative_distribution(
    table: pd.DataFrame,
    measurement: str = "equivalent_diameter",
    ax=None,
):
    """
    Plot the cumulative grain size distribution.
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    values = np.sort(table[measurement].dropna().to_numpy())

    y = np.arange(1, len(values) + 1) / len(values)

    ax.plot(
        values,
        y,
        lw=2,
    )

    ax.set_xlabel(measurement.replace("_", " ").title())
    ax.set_ylabel("Cumulative fraction")

    ax.set_ylim(0, 1)

    return fig, ax


def grain_measurement_distribution(
    table: pd.DataFrame,
    measurement: str = "equivalent_diameter",
    bins: int = 30,
    histogram: str = "count",  #  "count", "density", "percent"
    cumulative: bool = True,
    x_axis_name: str | None = None,
    ax=None,
):
    """
    Plot the distribution of a grain measurement.

    Parameters
    ----------
    table
        Grain measurements.

    measurement
        Column to plot.

    bins
        Number of histogram bins.

    histogram
        Normalize the histogram.

    cumulative
        Overlay the cumulative grain-size distribution.

    ax
        Existing matplotlib axis.

    Returns
    -------
    matplotlib.axes.Axes
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    values = table[measurement].dropna().to_numpy()

    if histogram == "count":
        weights = None
        density = False
        ylabel = "Number of grains"

    elif histogram == "density":
        weights = None
        density = True
        ylabel = "Probability density"

    elif histogram == "percent":
        weights = np.ones(len(values)) * 100 / len(values)
        density = False
        ylabel = "Grains (%)"

    else:
        raise ValueError("histogram must be one of ('count', 'density', 'percent').")

    ax.hist(
        values,
        bins=bins,
        density=density,
        weights=weights,
        color="lightgray",
        edgecolor="black",
    )

    if x_axis_name is None:
        ax.set_xlabel(measurement.replace("_", " ").title())
    else:
        ax.set_xlabel(x_axis_name)
    ax.set_ylabel(ylabel)

    # Cumulative curve
    if cumulative:
        ax2 = ax.twinx()

        values = np.sort(values)

        cumulative_values = np.arange(1, len(values) + 1) / len(values) * 100

        ax2.plot(
            values,
            cumulative_values,
            color="red",
            linewidth=2,
        )

        ax2.set_ylabel("Cumulative (%)")
        ax2.set_ylim(0, 100)

    fig.tight_layout()
    return fig, ax


def boxplot(
    table: pd.DataFrame,
    measurement: str = "equivalent_diameter",
    ax=None,
):
    """
    Boxplot of a grain measurement by sample.
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.figure

    table.boxplot(
        column=measurement,
        by="sample",
        figsize=(7, 5),
    )

    fig.suptitle("")
    ax.set_title(measurement.replace("_", " ").title())
    ax.set_xlabel("Sample")
    ax.set_ylabel(measurement.replace("_", " ").title())

    return fig, ax


def summary_statistics(
    table: pd.DataFrame,
):
    """
    Compute summary statistics for all numeric columns.
    """

    return table.describe()

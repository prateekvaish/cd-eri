"""Shared matplotlib styling for the figures in this project."""

RCPARAMS = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 17,
    'axes.labelsize': 20,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'axes.linewidth': 1.5,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 6, 'ytick.major.size': 6,
    'xtick.minor.size': 3, 'ytick.minor.size': 3,
    'xtick.major.width': 1.3, 'ytick.major.width': 1.3,
    'lines.linewidth': 2.6,
    'lines.markersize': 9,
    'savefig.bbox': 'tight',
}

# Chemical accuracy (mHa), used as a reference line in several plots.
CHEMICAL_ACCURACY = 1.594


def apply_style():
    """Apply the shared rcParams to the current matplotlib session."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(RCPARAMS)

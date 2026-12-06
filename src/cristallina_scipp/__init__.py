"""scipp views of SwissFEL/Cristallina data."""

from . import channels
from .catalogue import Catalogue
from .plot import plot_curves, plot_views, project
from .load import ROI, channel, crop, pixel_energies, reduce_scan, roi_intensities, scan_means, step, to_photons
from .series import add_field_angles, run_metadata, run_overview, run_readings, run_series, scan_state, split_series
from .series import _version

__version__ = _version()  # of the installed package, e.g. "0.1.1.dev3+gabc1234" between releases

__all__ = [
    "__version__",
    "ROI", 
    "Catalogue", 
    "channels", 
    "channel", 
    "step", 
    "reduce_scan", 
    "scan_means", 
    "roi_intensities", 
    "crop",
    "to_photons", 
    "pixel_energies", 
    "run_series", 
    "run_metadata", 
    "run_readings",
    "scan_state",
    "run_overview", 
    "split_series", 
    "add_field_angles",
    "plot_curves",
    "plot_views",
    "project",
    "project",
]

from . import completion as _completion

_completion.register()  # tab completion of group names, in an IPython session

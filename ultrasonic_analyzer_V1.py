"""
Ultrasonic Analyzer v4 - Python Port
=====================================
A PyQt5/Matplotlib GUI for analyzing ultrasonic waveform data from rock core samples.
Picks P-wave and S-wave arrivals across three orientations (Horizontal, 45deg, Vertical)
and computes velocities vs. depth.

Originally a MATLAB GUIDE application, ported to Python.

Requirements:
    pip install PyQt5 matplotlib numpy scipy openpyxl natsort

Usage:
    python ultrasonic_analyzer.py
"""

import sys
import os
import re
import pickle
import numpy as np
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QPushButton, QCheckBox, QLabel, QLineEdit,
    QFileDialog, QProgressDialog, QMessageBox, QSizePolicy,
    QDialog, QTextBrowser
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle as MplRectangle

from scipy.signal import butter, filtfilt, find_peaks
from scipy.io import loadmat

from vti_cij import compute_all_at_depth, DEFAULT_DENSITY

import traceback
from functools import wraps

try:
    from natsort import natsorted
except ImportError:
    def _natural_sort_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]
    def natsorted(lst):
        return sorted(lst, key=_natural_sort_key)

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


# =============================================================================
# Global Exception Handling — prevent PyQt5 from crashing on unhandled errors
# =============================================================================

def _global_exception_hook(exc_type, exc_value, exc_tb):
    """Show unhandled exceptions as a dialog instead of crashing the app."""
    tb_str = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))
    print(tb_str, file=sys.stderr)  # still print to console
    try:
        QMessageBox.critical(None, "Unhandled Error",
                             f"An unexpected error occurred:\n\n{exc_value}\n\n"
                             f"Details:\n{tb_str}")
    except Exception:
        pass  # if even the dialog fails, at least we printed to stderr

sys.excepthook = _global_exception_hook


def safe_slot(func):
    """Decorator that wraps GUI callbacks in try/except.
    Shows errors as message boxes and reports them in the status bar
    instead of letting PyQt5 terminate the application.
    """
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except Exception as e:
            tb_str = traceback.format_exc()
            print(tb_str, file=sys.stderr)
            QMessageBox.critical(self, "Error",
                                 f"Error in {func.__name__}:\n\n{e}\n\n"
                                 f"Details:\n{tb_str}")
            self.statusBar().showMessage(f"Error: {e}")
    return wrapper


# =============================================================================
# HRA Color Mapping — hardcoded for safe keeping
# Supports both numeric IDs (100-909) and name strings ("Purple0"-"Slate9")
# =============================================================================

# Name-based HRA color map: name → (R, G, B) in 0-255
HRA_NAME_RGB = {
    "Purple0": (128, 0, 128), "Purple1": (165, 0, 165), "Purple2": (191, 0, 191),
    "Purple3": (217, 0, 217), "Purple4": (255, 0, 255), "Purple5": (255, 52, 255),
    "Purple6": (255, 87, 255), "Purple7": (255, 122, 255), "Purple8": (255, 158, 255),
    "Purple9": (255, 210, 255),
    "Black0": (0, 0, 0), "Black1": (34, 34, 34), "Black2": (58, 58, 58),
    "Black3": (81, 81, 81), "Black4": (104, 104, 104), "Black5": (128, 128, 128),
    "Black6": (151, 151, 151), "Black7": (174, 174, 174), "Black8": (197, 197, 197),
    "Black9": (221, 221, 221),
    "Brown0": (128, 0, 0), "Brown1": (141, 41, 5), "Brown2": (154, 82, 11),
    "Brown3": (173, 115, 58), "Brown4": (192, 148, 104), "Brown5": (207, 142, 93),
    "Brown6": (218, 139, 87), "Brown7": (228, 136, 80), "Brown8": (239, 132, 73),
    "Brown9": (255, 128, 64),
    "Olive0": (128, 128, 0), "Olive1": (144, 144, 34), "Olive2": (156, 156, 58),
    "Olive3": (168, 168, 81), "Olive4": (179, 179, 104), "Olive5": (191, 191, 128),
    "Olive6": (203, 203, 151), "Olive7": (214, 214, 174), "Olive8": (226, 226, 197),
    "Olive9": (238, 238, 221),
    "Yellow0": (255, 240, 0), "Yellow1": (255, 255, 0), "Yellow2": (255, 255, 58),
    "Yellow3": (255, 255, 81), "Yellow4": (255, 255, 104), "Yellow5": (255, 255, 128),
    "Yellow6": (255, 255, 151), "Yellow7": (255, 255, 174), "Yellow8": (255, 255, 197),
    "Yellow9": (255, 255, 221),
    "Red0": (255, 0, 0), "Red1": (255, 34, 34), "Red2": (255, 58, 58),
    "Red3": (255, 81, 81), "Red4": (255, 104, 104), "Red5": (255, 128, 128),
    "Red6": (255, 151, 151), "Red7": (255, 174, 174), "Red8": (255, 197, 197),
    "Red9": (255, 221, 221),
    "Green0": (0, 100, 0), "Green1": (0, 146, 0), "Green2": (0, 177, 0),
    "Green3": (0, 208, 0), "Green4": (0, 255, 0), "Green5": (58, 255, 58),
    "Green6": (104, 255, 104), "Green7": (151, 255, 151), "Green8": (197, 255, 197),
    "Green9": (221, 255, 221),
    "Blue0": (0, 0, 128), "Blue1": (0, 0, 191), "Blue2": (0, 0, 255),
    "Blue3": (58, 58, 255), "Blue4": (55, 112, 255), "Blue5": (54, 149, 255),
    "Blue6": (52, 204, 255), "Blue7": (32, 223, 255), "Blue8": (19, 236, 255),
    "Blue9": (0, 255, 255),
    "Slate0": (20, 77, 107), "Slate1": (51, 100, 126), "Slate2": (73, 117, 140),
    "Slate3": (94, 133, 154), "Slate4": (115, 149, 167), "Slate5": (137, 166, 181),
    "Slate6": (159, 182, 194), "Slate7": (180, 198, 207), "Slate8": (201, 214, 221),
    "Slate9": (223, 231, 235),
}

# Numeric ID to name mapping: 100=Purple0, 101=Purple1, ..., 909=Slate9
_HRA_FAMILIES = ['Purple', 'Black', 'Brown', 'Olive', 'Yellow',
                  'Red', 'Green', 'Blue', 'Slate']
HRA_NUM_TO_NAME = {}
for fi, family in enumerate(_HRA_FAMILIES):
    base = (fi + 1) * 100
    for sub in range(10):
        HRA_NUM_TO_NAME[base + sub] = f"{family}{sub}"

# Numeric ID color map (for log HRA data which uses integers)
HRA_COLOR_MAP = {}
for num, name in HRA_NUM_TO_NAME.items():
    rgb = HRA_NAME_RGB[name]
    HRA_COLOR_MAP[num] = (rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0)


def get_hra_color(hra_key):
    """Get RGB color (0-1 range) for an HRA number (int) or name (str).

    Examples:
        get_hra_color(400) -> (0.502, 0.502, 0.0)   # Olive0
        get_hra_color("Red7") -> (1.0, 0.682, 0.682)
    """
    if isinstance(hra_key, str):
        rgb = HRA_NAME_RGB.get(hra_key, (128, 128, 128))
        return (rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0)
    else:
        return HRA_COLOR_MAP.get(int(hra_key), (0.5, 0.5, 0.5))


# =============================================================================
# Data Structure (mirrors fcn_InitializeData.m)
# =============================================================================

def initialize_data():
    """Create the initial data structure.

    Velocity.Values -> Nx4: [P_depth, Vp, S_depth, Vs]
    ArrivalTime.Values -> Nx3: [depth, P_time_sec, S_time_sec]
    Logs are stored as velocity (ft/sec), not slowness.
    Removed points use -1, not NaN. Plot filters by >0.
    """
    return {
        'Settings': {
            'FilePaths': {'Pathname': ''},
            'Experiment': {'Values': [0.7, 0.98994]},
        },
        'Output': {
            'ArrivalTime': {
                'Horizontal': {'Values': None},
                'Vertical': {'Values': None},
                'FortyFiveDeg': {'Values': None},
            },
            'Velocity': {
                'Horizontal': {'Values': None},
                'Vertical': {'Values': None},
                'FortyFiveDeg': {'Values': None},
            },
        },
        'Waveforms': {
            'Horizontal': {'Time': None, 'Amplitude': None, 'Depth': None},
            'Vertical': {'Time': None, 'Amplitude': None, 'Depth': None},
            'FortyFiveDeg': {'Time': None, 'Amplitude': None, 'Depth': None},
        },
        'Logs': {
            'DTCO': {'Values': None},
            'DTSM': {'Values': None},
            'HRA': {'Values': None},
            'CoreLogger': {'Values': None},
            'Density': {'Values': None},
        },
        'TXC': None,  # Triaxial data: list of dicts with keys:
                       # depth, hra_name, orientation, vp, vs1, vs2, hra_color
        'HQ_Depths': [],  # List of depths flagged as high quality
        'CurrentPlotPoint': None,
        'LegendString': [],
    }


# =============================================================================
# Depth Sorting (mirrors fcn_Data_Depth_Sort.m)
# =============================================================================

def data_depth_sort(data):
    """Sort all data arrays by depth column 0."""
    for orient in ['Horizontal', 'Vertical', 'FortyFiveDeg']:
        vel = data['Output']['Velocity'][orient]['Values']
        if vel is not None and len(vel) > 0:
            ic = np.argsort(vel[:, 0])
            data['Output']['Velocity'][orient]['Values'] = vel[ic]

        arr = data['Output']['ArrivalTime'][orient]['Values']
        if arr is not None and len(arr) > 0:
            ic = np.argsort(arr[:, 0])
            data['Output']['ArrivalTime'][orient]['Values'] = arr[ic]

        wf = data['Waveforms'][orient]
        if wf['Depth'] is not None and len(wf['Depth']) > 0:
            ic = np.argsort(wf['Depth'])
            wf['Depth'] = wf['Depth'][ic]
            if wf['Time'] is not None:
                wf['Time'] = wf['Time'][:, ic]
            if wf['Amplitude'] is not None:
                wf['Amplitude'] = wf['Amplitude'][:, ic]
    return data


# =============================================================================
# Velocity Recalculation (used by edit picks — recalculates ALL depths)
# =============================================================================

def recalc_all_velocities(data):
    """Recalculate ALL velocities from arrival times.

    Matches MATLAB formulas:
        Vp = (dlength/12) / (P_time - 0.599e-6)
        Vs = (dlength/12) / (S_time - 1e-7)
    """
    dlength = data['Settings']['Experiment']['Values'][0]
    dlength45 = data['Settings']['Experiment']['Values'][1]

    for orient in ['Horizontal', 'Vertical', 'FortyFiveDeg']:
        arr = data['Output']['ArrivalTime'][orient]['Values']
        vel = data['Output']['Velocity'][orient]['Values']
        if arr is None or vel is None:
            continue

        dist = dlength45 if orient == 'FortyFiveDeg' else dlength

        with np.errstate(divide='ignore', invalid='ignore'):
            vel[:, 1] = (dist / 12.0) / (arr[:, 1] - 0.599e-6)
            vel[:, 3] = (dist / 12.0) / (arr[:, 2] - 1e-7)

    return data


# =============================================================================
# Draggable Waveform Markers (replaces MATLAB datacursor datatips)
# =============================================================================

class DraggableMarker:
    """A marker that can be dragged along a waveform line on a matplotlib axes.

    Mimics MATLAB's datacursor datatips: the marker snaps to the nearest
    point on the waveform data when dragged.
    """

    def __init__(self, ax, canvas, t_data_us, amp_data, init_time_us,
                 color='blue', marker='s', label='P'):
        """
        Parameters
        ----------
        ax : matplotlib Axes
        canvas : FigureCanvas
        t_data_us : np.array — waveform time in microseconds
        amp_data : np.array — waveform amplitude
        init_time_us : float — initial marker time in microseconds
        color : str — marker color
        marker : str — marker shape ('s'=square for P, 'o'=circle for S)
        label : str — 'P' or 'S'
        """
        self.ax = ax
        self.canvas = canvas
        self.t_data_us = t_data_us
        self.amp_data = amp_data
        self.label = label
        self._dragging = False

        # Snap to nearest data point
        idx = np.argmin(np.abs(t_data_us - init_time_us))
        self.current_idx = idx
        self.time_us = t_data_us[idx]
        self.amplitude = amp_data[idx]

        # Draw marker (large, hollow)
        self.point, = ax.plot(
            self.time_us, self.amplitude, marker,
            color=color, markersize=11, markerfacecolor='none',
            markeredgewidth=2, picker=8, zorder=10
        )

        # Connect mouse events
        self._cid_press = canvas.mpl_connect('button_press_event', self._on_press)
        self._cid_motion = canvas.mpl_connect('motion_notify_event', self._on_motion)
        self._cid_release = canvas.mpl_connect('button_release_event', self._on_release)

    def _on_press(self, event):
        if event.inaxes != self.ax or event.button != 1:
            return
        # Check if click is near this marker
        contains, _ = self.point.contains(event)
        if contains:
            self._dragging = True

    def _on_motion(self, event):
        if not self._dragging or event.inaxes != self.ax:
            return
        # Snap to nearest waveform point
        idx = np.argmin(np.abs(self.t_data_us - event.xdata))
        self.current_idx = idx
        self.time_us = self.t_data_us[idx]
        self.amplitude = self.amp_data[idx]
        self.point.set_data([self.time_us], [self.amplitude])
        self.canvas.draw_idle()

    def _on_release(self, event):
        self._dragging = False

    def get_time_sec(self):
        """Return current marker time in seconds."""
        return self.time_us * 1e-6

    def disconnect(self):
        """Remove event handlers."""
        self.canvas.mpl_disconnect(self._cid_press)
        self.canvas.mpl_disconnect(self._cid_motion)
        self.canvas.mpl_disconnect(self._cid_release)


# =============================================================================
# Main GUI Window
# =============================================================================

class UltrasonicAnalyzer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ultrasonic Analyzer v4")
        self.setMinimumSize(1400, 800)

        self.data = initialize_data()
        self._markers = {}  # {orient: {'P': DraggableMarker, 'S': DraggableMarker}}
        self._wf_pan_state = {}  # for right-click pan on waveform plots
        self._density_warned = False  # only show default density dialog once
        self._build_ui()
        self._connect_signals()

    # =========================================================================
    # UI Construction
    # =========================================================================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)

        # ---- Left panel (controls) ----
        left_panel = QVBoxLayout()
        left_panel.setSpacing(6)

        self.user_picks_check = QCheckBox("User Picks")
        self.user_picks_check.setChecked(True)
        left_panel.addWidget(self.user_picks_check)

        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load")
        self.save_btn = QPushButton("Save")
        self.export_btn = QPushButton("Export")
        self.help_btn = QPushButton("?")
        self.load_btn.setMinimumHeight(30)
        self.save_btn.setMinimumHeight(30)
        self.export_btn.setMinimumHeight(30)
        self.help_btn.setMinimumHeight(30)
        self.help_btn.setMaximumWidth(30)
        self.help_btn.setFont(QFont("", -1, QFont.Bold))
        self.help_btn.setToolTip("Controls & QC Reference")
        btn_row.addWidget(self.load_btn)
        btn_row.addWidget(self.save_btn)
        btn_row.addWidget(self.export_btn)
        btn_row.addWidget(self.help_btn)
        left_panel.addLayout(btn_row)

        vel_group = QGroupBox()
        vel_grid = QGridLayout(vel_group)
        vel_grid.setSpacing(2)

        p_label = QLabel("P Velocities")
        p_label.setFont(QFont("", -1, QFont.Bold))
        s_label = QLabel("S Velocities")
        s_label.setFont(QFont("", -1, QFont.Bold))
        vel_grid.addWidget(p_label, 0, 0)
        vel_grid.addWidget(s_label, 0, 1)

        self.vp_corelogger_check = QCheckBox("Vp Core Logger")
        self.vs_dtsm_check = QCheckBox("Vs DTSM")
        self.vp_dtco_check = QCheckBox("Vp DTCO")
        self.vs_horiz_check = QCheckBox("Vs Horiz.")
        self.vp_horiz_check = QCheckBox("Vp Horiz.")
        self.vs_vert_check = QCheckBox("Vs Vert.")
        self.vp_vert_check = QCheckBox("Vp Vert")
        self.vs_45deg_check = QCheckBox("Vs 45deg")
        self.vp_45deg_check = QCheckBox("Vp 45deg")

        for cb in [self.vp_corelogger_check, self.vs_dtsm_check, self.vp_dtco_check,
                   self.vs_horiz_check, self.vp_horiz_check, self.vs_vert_check,
                   self.vp_vert_check, self.vs_45deg_check, self.vp_45deg_check]:
            cb.setChecked(True)

        vel_grid.addWidget(self.vp_corelogger_check, 1, 0)
        vel_grid.addWidget(self.vs_dtsm_check, 1, 1)
        vel_grid.addWidget(self.vp_dtco_check, 2, 0)
        vel_grid.addWidget(self.vs_horiz_check, 2, 1)
        vel_grid.addWidget(self.vp_horiz_check, 3, 0)
        vel_grid.addWidget(self.vs_vert_check, 3, 1)
        vel_grid.addWidget(self.vp_vert_check, 4, 0)
        vel_grid.addWidget(self.vs_45deg_check, 4, 1)
        vel_grid.addWidget(self.vp_45deg_check, 5, 0)

        self.update_btn = QPushButton("Update")
        self.update_btn.setMinimumHeight(28)
        vel_grid.addWidget(self.update_btn, 5, 1)
        left_panel.addWidget(vel_group)

        # TXC (Triaxial) data controls
        txc_group = QGroupBox("Triaxial (TXC)")
        txc_grid = QGridLayout(txc_group)
        txc_grid.setSpacing(2)
        self.txc_vp_check = QCheckBox("TXC Vp")
        self.txc_vs_check = QCheckBox("TXC Vs")
        self.txc_vp_check.setChecked(True)
        self.txc_vs_check.setChecked(True)
        self.load_txc_btn = QPushButton("Load TXC")
        self.load_txc_btn.setMinimumHeight(26)
        txc_grid.addWidget(self.txc_vp_check, 0, 0)
        txc_grid.addWidget(self.txc_vs_check, 0, 1)
        txc_grid.addWidget(self.load_txc_btn, 1, 0, 1, 2)
        left_panel.addWidget(txc_group)

        settings_group = QGroupBox("Settings")
        settings_grid = QGridLayout(settings_group)
        self.vh_distance_text = QLineEdit("0.7")
        self.deg45_distance_text = QLineEdit("0.98994")
        settings_grid.addWidget(self.vh_distance_text, 0, 0)
        settings_grid.addWidget(QLabel("V & H Distance (in)"), 0, 1)
        settings_grid.addWidget(self.deg45_distance_text, 1, 0)
        settings_grid.addWidget(QLabel("45deg Distance (in)"), 1, 1)
        left_panel.addWidget(settings_group)

        nav_group = QGroupBox()
        nav_layout = QVBoxLayout(nav_group)
        self.next_btn = QPushButton("Next")
        self.prev_btn = QPushButton("Previous")
        self.next_btn.setMinimumHeight(28)
        self.prev_btn.setMinimumHeight(28)
        nav_layout.addWidget(self.next_btn)
        nav_layout.addWidget(self.prev_btn)
        left_panel.addWidget(nav_group)

        view_group = QGroupBox()
        view_grid = QGridLayout(view_group)
        self.auto_ylim_check = QCheckBox("Auto Ylim")
        self.auto_ylim_check.setChecked(True)
        self.xlim_text = QLineEdit("15")
        self.depth_text = QLineEdit("")
        view_grid.addWidget(self.auto_ylim_check, 0, 0)
        view_grid.addWidget(QLabel("Depth"), 0, 1)
        view_grid.addWidget(QLabel("Xlim"), 1, 0)
        view_grid.addWidget(self.depth_text, 1, 1)
        view_grid.addWidget(self.xlim_text, 2, 0)
        left_panel.addWidget(view_group)

        self.edit_picks_btn = QPushButton("Edit Picks")
        self.edit_picks_btn.setMinimumHeight(32)
        left_panel.addWidget(self.edit_picks_btn)

        remove_group = QGroupBox()
        remove_grid = QGridLayout(remove_group)
        self.remove_ph_btn = QPushButton("Remove Ph")
        self.remove_sh_btn = QPushButton("Remove Sh")
        self.remove_p45_btn = QPushButton("Remove P45")
        self.remove_s45_btn = QPushButton("Remove S45")
        self.remove_pv_btn = QPushButton("Remove Pv")
        self.remove_sv_btn = QPushButton("Remove Sv")
        remove_grid.addWidget(self.remove_ph_btn, 0, 0)
        remove_grid.addWidget(self.remove_sh_btn, 0, 1)
        remove_grid.addWidget(self.remove_p45_btn, 1, 0)
        remove_grid.addWidget(self.remove_s45_btn, 1, 1)
        remove_grid.addWidget(self.remove_pv_btn, 2, 0)
        remove_grid.addWidget(self.remove_sv_btn, 2, 1)
        self.restore_btn = QPushButton("Restore Picks")
        self.restore_btn.setMinimumHeight(26)
        remove_grid.addWidget(self.restore_btn, 3, 0, 1, 2)
        left_panel.addWidget(remove_group)

        self.hq_btn = QPushButton("\u2605 Flag High Quality")
        self.hq_btn.setMinimumHeight(30)
        self.hq_btn.setCheckable(True)
        self.hq_btn.setStyleSheet(
            "QPushButton { font-weight: bold; }"
            "QPushButton:checked { background-color: #44bb44; color: white; }")
        left_panel.addWidget(self.hq_btn)

        # C13 method toggle
        self.c13_ps_check = QCheckBox("C13: use Vp45 + Vs45")
        self.c13_ps_check.setChecked(False)
        self.c13_ps_check.setToolTip(
            "Checked: C13 from both Vp_45 and Vs_45 (Eq. 12, Sassen && Abell 2021)\n"
            "Unchecked: C13 from Christoffel quasi-P eigenvalue (Vp_45 only)")
        left_panel.addWidget(self.c13_ps_check)

        left_panel.addStretch()

        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setFixedWidth(220)
        main_layout.addWidget(left_widget)

        # ---- Center panel (QC flags strip + velocity plot) ----
        self.vel_figure = Figure(figsize=(5, 8))
        self.vel_canvas = FigureCanvas(self.vel_figure)

        # Two axes: thin QC strip on top, velocity plot below
        gs = self.vel_figure.add_gridspec(2, 1, height_ratios=[2, 16], hspace=0.02)
        self.qc_ax = self.vel_figure.add_subplot(gs[0])
        self.vel_ax = self.vel_figure.add_subplot(gs[1])

        self.qc_ax.set_xlim(0, 6)
        self.qc_ax.set_ylim(0, 1)
        self.qc_ax.axis('off')

        self.vel_ax.set_xlabel("Velocity (ft/sec)")
        self.vel_ax.set_ylabel("Depth (ft)")
        self.vel_ax.invert_yaxis()
        self.vel_figure.subplots_adjust(top=0.97, bottom=0.07, left=0.15, right=0.95)

        # Add matplotlib navigation toolbar (zoom/pan buttons)
        self.vel_toolbar = NavigationToolbar(self.vel_canvas, self)

        # Put toolbar above the canvas in a small widget so layout stays consistent
        vel_vbox = QVBoxLayout()
        vel_vbox.setContentsMargins(0, 0, 0, 0)
        vel_vbox.addWidget(self.vel_toolbar)
        vel_vbox.addWidget(self.vel_canvas)
        vel_widget = QWidget()
        vel_widget.setLayout(vel_vbox)
        main_layout.addWidget(vel_widget, stretch=5)

        # Connect scroll-wheel zoom for the velocity axes
        self._vel_scroll_cid = self.vel_canvas.mpl_connect('scroll_event', self._on_vel_scroll)


        # ---- Right panel (waveform plots) ----
        right_panel = QVBoxLayout()
        right_panel.setSpacing(2)

        self.wf_h_figure = Figure(figsize=(5, 2.5))
        self.wf_h_canvas = FigureCanvas(self.wf_h_figure)
        self.wf_h_ax = self.wf_h_figure.add_subplot(111)
        self.wf_h_ax.set_title("Horizontal", fontsize=10, fontweight='bold', loc='left')
        self.wf_h_ax.set_xticklabels([])
        self.wf_h_figure.tight_layout()
        right_panel.addWidget(self.wf_h_canvas)

        self.wf_45_figure = Figure(figsize=(5, 2.5))
        self.wf_45_canvas = FigureCanvas(self.wf_45_figure)
        self.wf_45_ax = self.wf_45_figure.add_subplot(111)
        self.wf_45_ax.set_title("45 deg", fontsize=10, fontweight='bold', loc='left')
        self.wf_45_ax.set_xticklabels([])
        self.wf_45_figure.tight_layout()
        right_panel.addWidget(self.wf_45_canvas)

        self.wf_v_figure = Figure(figsize=(5, 2.5))
        self.wf_v_canvas = FigureCanvas(self.wf_v_figure)
        self.wf_v_ax = self.wf_v_figure.add_subplot(111)
        self.wf_v_ax.set_title("Vertical", fontsize=10, fontweight='bold', loc='left')
        self.wf_v_ax.set_xlabel("Time (\u03bcsec)")
        self.wf_v_figure.tight_layout()
        right_panel.addWidget(self.wf_v_canvas)

        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        main_layout.addWidget(right_widget, stretch=4)

        # Connect scroll-wheel zoom and right-click pan for waveform axes
        self._wf_axes_info = [
            (self.wf_h_canvas, self.wf_h_ax, self.wf_h_figure),
            (self.wf_45_canvas, self.wf_45_ax, self.wf_45_figure),
            (self.wf_v_canvas, self.wf_v_ax, self.wf_v_figure),
        ]
        for canvas, ax, fig in self._wf_axes_info:
            canvas.mpl_connect('scroll_event',
                lambda ev, a=ax, c=canvas: self._on_wf_scroll(ev, a, c))
            canvas.mpl_connect('button_press_event',
                lambda ev, a=ax, c=canvas: self._on_wf_press(ev, a, c))
            canvas.mpl_connect('motion_notify_event',
                lambda ev, a=ax, c=canvas: self._on_wf_motion(ev, a, c))
            canvas.mpl_connect('button_release_event',
                lambda ev, a=ax, c=canvas: self._on_wf_release(ev, a, c))

    def _on_vel_scroll(self, event):
        """Scroll-wheel zoom for the velocity plot (zoom centered at cursor)."""
        if event.inaxes != self.vel_ax:
            return

        step = getattr(event, 'step', None)
        if step is None:
            step = 1 if getattr(event, 'button', None) == 'up' else -1

        base_scale = 1.2
        scale = base_scale ** (-step)

        xdata = event.xdata
        ydata = event.ydata
        if xdata is None or ydata is None:
            return

        xmin, xmax = self.vel_ax.get_xlim()
        ymin, ymax = self.vel_ax.get_ylim()

        new_xmin = xdata - (xdata - xmin) * scale
        new_xmax = xdata + (xmax - xdata) * scale
        new_ymin = ydata - (ydata - ymin) * scale
        new_ymax = ydata + (ymax - ydata) * scale

        self.vel_ax.set_xlim(new_xmin, new_xmax)
        self.vel_ax.set_ylim(new_ymin, new_ymax)
        self.vel_canvas.draw_idle()

    # ---- Waveform scroll-wheel zoom and right-click pan ----

    def _on_wf_scroll(self, event, ax, canvas):
        """Scroll-wheel zoom for waveform plots.

        Default:       zoom both axes (centered at cursor)
        Shift+scroll:  zoom amplitude only (y-axis)
        Ctrl+scroll:   zoom time only (x-axis)
        """
        if event.inaxes != ax:
            return
        step = getattr(event, 'step', None)
        if step is None:
            step = 1 if getattr(event, 'button', None) == 'up' else -1

        base_scale = 1.3
        scale = base_scale ** (-step)
        xdata, ydata = event.xdata, event.ydata
        if xdata is None or ydata is None:
            return

        # Qt modifier keys are reliable; matplotlib event.key is not on Windows
        modifiers = QApplication.keyboardModifiers()
        zoom_x = True
        zoom_y = True
        if modifiers & Qt.ShiftModifier:
            zoom_x = False      # y-only
        elif modifiers & Qt.ControlModifier:
            zoom_y = False      # x-only

        if zoom_x:
            xmin, xmax = ax.get_xlim()
            ax.set_xlim(xdata - (xdata - xmin) * scale,
                         xdata + (xmax - xdata) * scale)
        if zoom_y:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ydata - (ydata - ymin) * scale,
                         ydata + (ymax - ydata) * scale)

        canvas.draw_idle()

    def _on_wf_press(self, event, ax, canvas):
        """Start right-click pan on a waveform plot."""
        if event.inaxes != ax or event.button != 3:
            return
        cid = id(canvas)
        self._wf_pan_state[cid] = {
            'x0': event.xdata, 'y0': event.ydata,
            'xlim': ax.get_xlim(), 'ylim': ax.get_ylim(),
        }

    def _on_wf_motion(self, event, ax, canvas):
        """Pan waveform plot while right-button is held."""
        cid = id(canvas)
        state = self._wf_pan_state.get(cid)
        if state is None or event.inaxes != ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        dx = state['x0'] - event.xdata
        dy = state['y0'] - event.ydata
        ax.set_xlim(state['xlim'][0] + dx, state['xlim'][1] + dx)
        ax.set_ylim(state['ylim'][0] + dy, state['ylim'][1] + dy)
        canvas.draw_idle()

    def _on_wf_release(self, event, ax, canvas):
        """End right-click pan."""
        cid = id(canvas)
        if event.button == 3 and cid in self._wf_pan_state:
            del self._wf_pan_state[cid]


    def _connect_signals(self):
        self.load_btn.clicked.connect(self.on_load)
        self.save_btn.clicked.connect(self.on_save)
        self.export_btn.clicked.connect(self.on_export)
        self.help_btn.clicked.connect(self.on_help)
        self.update_btn.clicked.connect(self.on_update)
        self.next_btn.clicked.connect(self.on_next)
        self.prev_btn.clicked.connect(self.on_previous)
        self.edit_picks_btn.clicked.connect(self.on_edit_picks)

        self.remove_ph_btn.clicked.connect(lambda: self.on_remove_p('Horizontal'))
        self.remove_sh_btn.clicked.connect(lambda: self.on_remove_s('Horizontal'))
        self.remove_p45_btn.clicked.connect(lambda: self.on_remove_p('FortyFiveDeg'))
        self.remove_s45_btn.clicked.connect(lambda: self.on_remove_s('FortyFiveDeg'))
        self.remove_pv_btn.clicked.connect(lambda: self.on_remove_p('Vertical'))
        self.remove_sv_btn.clicked.connect(lambda: self.on_remove_s('Vertical'))
        self.load_txc_btn.clicked.connect(self.on_load_txc)
        self.restore_btn.clicked.connect(self.on_restore_pick)
        self.hq_btn.clicked.connect(self.on_toggle_hq)
        self.c13_ps_check.stateChanged.connect(self._on_c13_mode_changed)

    # =========================================================================
    # Keyboard Shortcuts (N=next, B=previous, V=edit picks)
    # =========================================================================
    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_N:
            self.on_next()
        elif key == Qt.Key_B:
            self.on_previous()
        elif key == Qt.Key_V:
            self.on_edit_picks()
        else:
            super().keyPressEvent(event)

    # =========================================================================
    # Help Dialog
    # =========================================================================
    def on_help(self, _checked=False):
        """Show a reference dialog for controls and QC indicators."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Controls & QC Reference")
        dlg.setMinimumSize(520, 600)
        layout = QVBoxLayout(dlg)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(False)
        browser.setHtml("""
        <style>
            body { font-family: Segoe UI, Arial, sans-serif; font-size: 10pt; }
            h2 { color: #1a1a6e; margin-top: 14px; margin-bottom: 4px; }
            h3 { color: #333399; margin-top: 10px; margin-bottom: 2px; }
            table { border-collapse: collapse; width: 100%; margin: 4px 0; }
            td, th { border: 1px solid #bbb; padding: 4px 8px; font-size: 9pt; }
            th { background: #d0d0e8; text-align: left; }
            .key { font-family: Consolas, monospace; font-weight: bold;
                   background: #eee; padding: 1px 5px; border: 1px solid #ccc;
                   border-radius: 3px; }
            .green { background: #44bb44; color: white; padding: 2px 8px;
                     border-radius: 3px; font-weight: bold; }
            .red { background: #dd3333; color: white; padding: 2px 8px;
                   border-radius: 3px; font-weight: bold; }
            .gray { background: #cccccc; color: #666; padding: 2px 8px;
                    border-radius: 3px; }
        </style>

        <h2>Keyboard Shortcuts</h2>
        <table>
            <tr><th>Key</th><th>Action</th></tr>
            <tr><td><span class="key">N</span></td><td>Navigate to next depth</td></tr>
            <tr><td><span class="key">B</span></td><td>Navigate to previous depth</td></tr>
            <tr><td><span class="key">V</span></td><td>Commit pick edits (read dragged marker positions)</td></tr>
        </table>

        <h2>Velocity Plot Controls</h2>
        <table>
            <tr><th>Action</th><th>Effect</th></tr>
            <tr><td>Scroll wheel</td><td>Zoom both axes (centered on cursor)</td></tr>
            <tr><td>Toolbar buttons</td><td>Pan, zoom, home, save image</td></tr>
        </table>

        <h2>Waveform Plot Controls</h2>
        <table>
            <tr><th>Action</th><th>Effect</th></tr>
            <tr><td>Scroll wheel</td><td>Zoom both axes</td></tr>
            <tr><td><span class="key">Ctrl</span> + scroll</td><td>Zoom time axis only</td></tr>
            <tr><td><span class="key">Shift</span> + scroll</td><td>Zoom amplitude axis only</td></tr>
            <tr><td>Right-click drag</td><td>Pan the view</td></tr>
            <tr><td>Left-click drag (on marker)</td><td>Drag P/S pick along waveform</td></tr>
        </table>

        <h2>Pick Editing Workflow</h2>
        <ol>
            <li>Navigate to a depth with <span class="key">N</span> / <span class="key">B</span></li>
            <li>Drag the blue square (P) or red circle (S) markers to new positions</li>
            <li>Press <span class="key">V</span> or click <b>Edit Picks</b> to commit &mdash;
                picks are sorted (earlier = P, later = S) and all velocities are recalculated</li>
        </ol>
        <p><b>Remove buttons:</b> Set the P or S pick to &minus;1 (removed from velocity plot).<br>
        <b>Restore Picks:</b> Re-adds default markers at 5 &mu;s (P) and 8 &mu;s (S) for any
        removed picks at the current depth. Drag them to the correct position, then press
        <span class="key">V</span>.</p>

        <h2>QC Indicator Flags</h2>
        <p>Six colored boxes above the velocity plot, computed at each depth from the
        VTI stiffness tensor (C<sub>ij</sub>) and dynamic moduli:</p>
        <table>
            <tr><th>#</th><th>Label</th><th><span class="green">Green</span></th>
                <th><span class="red">Red</span></th></tr>
            <tr><td>1</td><td><b>TI Stable</b></td>
                <td>All VTI stability conditions pass<br>
                    <small>(C<sub>11</sub>,C<sub>33</sub>,C<sub>44</sub>,C<sub>66</sub> &gt; 0;
                    C<sub>11</sub> &gt; |C<sub>12</sub>|;
                    C<sub>11</sub>&middot;C<sub>33</sub> &gt; C<sub>13</sub>&sup2;;
                    (C<sub>11</sub>+C<sub>12</sub>)&middot;C<sub>33</sub> &gt;
                    2&middot;C<sub>13</sub>&sup2;)</small></td>
                <td>Any condition violated</td></tr>
            <tr><td>2</td><td><b>&nu;<sub>V</sub></b></td>
                <td>0 &lt; &nu;<sub>V</sub> &lt; 0.5</td>
                <td>Out of range</td></tr>
            <tr><td>3</td><td><b>&nu;<sub>H</sub></b></td>
                <td>0 &lt; &nu;<sub>H</sub> &lt; 0.5</td>
                <td>Out of range</td></tr>
            <tr><td>4</td><td><b>&nu;<sub>HH</sub></b></td>
                <td>0 &lt; &nu;<sub>HH</sub> &lt; 0.5</td>
                <td>Out of range</td></tr>
            <tr><td>5</td><td><b>E Valid</b></td>
                <td>E<sub>V</sub> &gt; 0 and E<sub>H</sub> &gt; 0</td>
                <td>Either negative or zero</td></tr>
            <tr><td>6</td><td><b>C<sub>13</sub> Direct</b></td>
                <td>Christoffel or P+S combined solve succeeded</td>
                <td>Fell back to elliptic approximation</td></tr>
        </table>
        <p><span class="gray">Gray boxes</span> appear when velocity data is missing
        (removed picks) and C<sub>ij</sub> cannot be computed.</p>

        <h3>C<sub>13</sub> Method Toggle</h3>
        <p>The checkbox <b>"C13: use Vp45 + Vs45"</b> switches how C<sub>13</sub> is computed:</p>
        <table>
            <tr><th>Mode</th><th>Formula</th><th>When to use</th></tr>
            <tr><td><b>Unchecked</b> (default)</td>
                <td>Christoffel quasi-P eigenvalue (Vp<sub>45</sub> only)</td>
                <td>Standard approach; uses one 45&deg; measurement</td></tr>
            <tr><td><b>Checked</b></td>
                <td>C<sub>13</sub> = &radic;(4&rho;&sup2;(Vp<sub>45</sub>&sup2; &minus;
                    Vs<sub>45</sub>&sup2;)&sup2; &minus; (C<sub>11</sub>&minus;C<sub>33</sub>)&sup2;)/4)
                    &minus; C<sub>44</sub></td>
                <td>More robust; Vp&sup2;&minus;Vs&sup2; cancels systematic errors.
                    Requires valid Vs<sub>45</sub> pick.</td></tr>
        </table>

        <h3>What do red flags mean?</h3>
        <p>Red does not necessarily mean the data is wrong &mdash; it means the picks at that
        depth produce values outside physically expected bounds. Common causes: noisy
        waveforms, P/S pick swap, or measurement artifacts. Adjust the picks and press
        <span class="key">V</span> to recompute.</p>
        """)

        layout.addWidget(browser)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.close)
        layout.addWidget(close_btn)
        dlg.exec_()

    # =========================================================================
    # Helper: find depth position from text box
    # =========================================================================
    def _get_depth_position(self):
        """Find index of closest depth to depth text box value."""
        depths = self.data['Waveforms']['Horizontal']['Depth']
        if depths is None or len(depths) == 0:
            return None
        try:
            user_depth = float(self.depth_text.text())
        except (ValueError, TypeError):
            return None
        return int(np.argmin(np.abs(depths - user_depth)))

    # =========================================================================
    # Density lookup and Cij/QC computation
    # =========================================================================
    def _get_density_at_depth(self, depth):
        """Get density at a core depth from log data (nearest within 0.5 ft).
        Falls back to DEFAULT_DENSITY if no log density is available.
        """
        density_log = self.data['Logs']['Density']['Values']
        if density_log is not None and len(density_log) > 0:
            log_depths = density_log[:, 0]
            idx = np.argmin(np.abs(log_depths - depth))
            if abs(log_depths[idx] - depth) <= 0.5:
                return float(density_log[idx, 1])

        # No density available — warn once
        if not self._density_warned:
            self._density_warned = True
            QMessageBox.information(
                self, "Default Density",
                f"No log density found at core depths.\n"
                f"Using default density of {DEFAULT_DENSITY} g/cc (typical shale).\n\n"
                f"This affects all Cij and moduli calculations.")
        return DEFAULT_DENSITY

    def _update_qc_flags(self, dp):
        """Compute Cij, moduli, and QC flags at depth index dp, then draw flags."""
        ax = self.qc_ax
        ax.clear()
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 2.0)
        ax.axis('off')

        # Get velocities at this depth (all 3 orientations)
        vel_h = self.data['Output']['Velocity']['Horizontal']['Values']
        vel_v = self.data['Output']['Velocity']['Vertical']['Values']
        vel_f = self.data['Output']['Velocity']['FortyFiveDeg']['Values']

        if (vel_h is None or vel_v is None or vel_f is None or
                dp >= len(vel_h) or dp >= len(vel_v) or dp >= len(vel_f)):
            self.vel_canvas.draw_idle()
            return

        Vp_H = vel_h[dp, 1]
        Vs_H = vel_h[dp, 3]
        Vp_V = vel_v[dp, 1]
        Vs_V = vel_v[dp, 3]
        Vp_45 = vel_f[dp, 1]
        Vs_45 = vel_f[dp, 3]

        # Check which velocities are needed
        c13_mode = self._get_c13_mode()
        required = [Vp_H, Vs_H, Vp_V, Vs_V, Vp_45]
        if c13_mode == 'ps_combined':
            required.append(Vs_45)

        # Skip if any required velocity is invalid (removed = -1, or <= 0)
        for v in required:
            if v is None or v <= 0 or not np.isfinite(v):
                # Draw gray boxes for "no data"
                for i in range(6):
                    ax.add_patch(MplRectangle(
                        (i + 0.05, 0.1), 0.9, 0.8,
                        facecolor='#cccccc', edgecolor='#999999', linewidth=0.8))
                    ax.text(i + 0.5, 0.5, '?', ha='center', va='center',
                            fontsize=8, color='#666666')
                self.vel_canvas.draw_idle()
                return

        depth = vel_h[dp, 0]
        rho = self._get_density_at_depth(depth)

        # Compute everything via the module
        result = compute_all_at_depth(Vp_H, Vs_H, Vp_V, Vs_V, Vp_45, rho,
                                       Vs_45=Vs_45, c13_mode=c13_mode)
        if result is None:
            self.vel_canvas.draw_idle()
            return

        qc_flags = result['qc']
        moduli = result['moduli']
        thomsen = result['thomsen']

        # Draw the 6 QC flag boxes
        for i, flag in enumerate(qc_flags):
            color = '#44bb44' if flag['passed'] else '#dd3333'
            ax.add_patch(MplRectangle(
                (i + 0.05, 0.1), 0.9, 0.8,
                facecolor=color, edgecolor='#333333', linewidth=0.8))
            ax.text(i + 0.5, 0.5, flag['label'], ha='center', va='center',
                    fontsize=7, fontweight='bold', color='white')

        # Value labels above boxes:
        #   Index 1: nu_V,  Index 2: nu_H,  Index 3: nu_HH
        #   Index 4: E_H (Mpsi),  Index 5: E_V (Mpsi)
        val_labels = {}
        nu_v = moduli.get('nu_V', np.nan)
        nu_h = moduli.get('nu_H', np.nan)
        nu_hh = moduli.get('nu_HH', np.nan)
        e_v = moduli.get('E_V', np.nan)
        e_h = moduli.get('E_H', np.nan)

        if np.isfinite(nu_v):
            val_labels[1] = f'{nu_v:.2f}'
        if np.isfinite(nu_h):
            val_labels[2] = f'{nu_h:.2f}'
        if np.isfinite(nu_hh):
            val_labels[3] = f'{nu_hh:.2f}'
        if np.isfinite(e_h):
            val_labels[4] = f'Eh {e_h/1e6:.2f}M'
        if np.isfinite(e_v):
            val_labels[5] = f'Ev {e_v/1e6:.2f}M'

        for i, txt in val_labels.items():
            ax.text(i + 0.5, 1.3, txt, ha='center', va='bottom',
                    fontsize=10, fontweight='bold', color='#333333')

        self.vel_canvas.draw_idle()

    # =========================================================================
    # Load
    # =========================================================================
    @safe_slot
    def on_load(self, _checked=False):
        # First ask: saved session or raw data?
        msg = QMessageBox(self)
        msg.setWindowTitle("Load Data")
        msg.setText("What would you like to load?")
        saved_btn = msg.addButton("Saved Session (.pkl / .mat)", QMessageBox.ActionRole)
        raw_btn = msg.addButton("Raw Waveform Data", QMessageBox.ActionRole)
        csv_btn = msg.addButton("Import Velocities (CSV)", QMessageBox.ActionRole)
        merge_btn = msg.addButton("Merge Session (.pkl)", QMessageBox.ActionRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec_()

        clicked = msg.clickedButton()
        if clicked == saved_btn:
            self._load_saved_session()
        elif clicked == raw_btn:
            self._load_raw_session()
        elif clicked == csv_btn:
            self._import_velocities_csv()
        elif clicked == merge_btn:
            self._merge_session()

    def _load_saved_session(self):
        """Load a previously saved .pkl or .mat file."""
        fname, _ = QFileDialog.getOpenFileName(
            self, "Pick a saved session", "",
            "Saved Sessions (*.pkl *.mat);;Pickle files (*.pkl);;"
            "MAT files (*.mat);;All Files (*.*)")
        if not fname:
            return

        ext = os.path.splitext(fname)[1].lower()

        if ext == '.pkl':
            with open(fname, 'rb') as f:
                self.data = pickle.load(f)
            self.data = data_depth_sort(self.data)
            self._after_load()

        elif ext == '.mat':
            self._load_mat_file(fname)

    def _merge_session(self):
        """Merge another .pkl session into the current one.

        Combines depths from both sessions. Assumes different depth ranges
        with the same accessory data (logs, TXC). Keeps the current session's
        logs, TXC, and settings; stacks velocity, arrival time, and waveform
        data by depth.
        """
        # Must have a session loaded first
        vel_h = self.data['Output']['Velocity']['Horizontal']['Values']
        if vel_h is None or len(vel_h) == 0:
            QMessageBox.warning(self, "Merge Error",
                "Load a session first before merging another into it.")
            return

        fname, _ = QFileDialog.getOpenFileName(
            self, "Pick a session to merge", "",
            "Pickle files (*.pkl);;All Files (*.*)")
        if not fname:
            return

        try:
            with open(fname, 'rb') as f:
                other = pickle.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Merge Error", f"Failed to load:\n{e}")
            return

        n_before = len(vel_h)
        n_added = 0

        # Stack velocity and arrival time arrays (rows = depths)
        for orient in ['Horizontal', 'Vertical', 'FortyFiveDeg']:
            for cat in ['Velocity', 'ArrivalTime']:
                va = self.data['Output'][cat][orient]['Values']
                vb = other.get('Output', {}).get(cat, {}).get(orient, {}).get('Values')
                if va is not None and vb is not None and len(vb) > 0:
                    self.data['Output'][cat][orient]['Values'] = np.vstack([va, vb])
                    if cat == 'Velocity' and orient == 'Horizontal':
                        n_added = len(vb)

            # Stack waveforms (columns = depths)
            wa = self.data['Waveforms'][orient]
            wb = other.get('Waveforms', {}).get(orient, {})
            wb_depth = wb.get('Depth')
            if wa['Depth'] is not None and wb_depth is not None and len(wb_depth) > 0:
                wa['Depth'] = np.concatenate([wa['Depth'], wb_depth])
                if wa['Time'] is not None and wb.get('Time') is not None:
                    wa['Time'] = np.hstack([wa['Time'], wb['Time']])
                if wa['Amplitude'] is not None and wb.get('Amplitude') is not None:
                    wa['Amplitude'] = np.hstack([wa['Amplitude'], wb['Amplitude']])

        # Merge HQ flags
        other_hq = other.get('HQ_Depths', [])
        if other_hq:
            existing_hq = self.data.get('HQ_Depths', [])
            self.data['HQ_Depths'] = list(set(existing_hq + other_hq))

        # Sort everything by depth
        self.data = data_depth_sort(self.data)

        # Refresh display
        self.plot_velocity()
        dp = self._get_depth_position()
        if dp is not None:
            self._navigate_waveform(0)

        n_total = len(self.data['Output']['Velocity']['Horizontal']['Values'])
        self.statusBar().showMessage(
            f"Merged {n_added} depths from {os.path.basename(fname)}. "
            f"Total: {n_total} depths (was {n_before}).")
        QMessageBox.information(self, "Merge Complete",
            f"Merged {n_added} new depth points.\n\n"
            f"Before: {n_before} depths\n"
            f"After: {n_total} depths\n\n"
            f"Logs and TXC kept from current session.\n"
            f"Save to preserve the merged result.")

    def _load_raw_session(self):
        """Load raw waveform data by selecting the data folder.

        Expects a folder containing numbered subfolders, each with
        tab-delimited waveform files. The code scans one level up
        from the selected folder (matching MATLAB behavior).
        """
        # User picks the folder containing the waveform files
        # (e.g., "Pinaquanah-1PH C1B1" — the code will go up one level
        #  to find all sample folders, matching MATLAB behavior)
        data_dir = QFileDialog.getExistingDirectory(
            self,
            "Select the folder containing waveform files (e.g., the well/sample folder)",
            "", QFileDialog.ShowDirsOnly)
        if not data_dir:
            return

        pathname = data_dir + os.sep

        # Ask for the log file
        logfile, _ = QFileDialog.getOpenFileName(
            self, "Pick a log file", pathname,
            "Excel files (*.xlsx);;All Files (*.*)")
        if not logfile:
            return

        self.data = initialize_data()
        self.data['Settings']['FilePaths']['Pathname'] = pathname
        self._load_raw_data(pathname, logfile)

    def _import_velocities_csv(self):
        """Import velocities from CSV and back-calculate arrival times.

        Expected CSV format (header row required):
            Depth, Vp_H, Vs_H, Vp_V, Vs_V, Vp_45, Vs_45

        Column names are flexible — the code matches by position (first 7 columns).
        Blank cells or values <= 0 are treated as removed picks (-1).

        Two modes of operation:
        - If a session is already loaded (waveforms exist): updates velocities
          and arrival times at matching depths. Waveform markers will reflect
          the new pick positions.
        - If no session is loaded: creates velocity and arrival time arrays
          from the CSV. Velocity plot and QC flags work, but waveforms are
          not available.

        Back-calculation of arrival times from velocities:
            P_time = (distance_in / 12) / Vp + 0.599e-6
            S_time = (distance_in / 12) / Vs + 1e-7
        """
        fname, _ = QFileDialog.getOpenFileName(
            self, "Import Velocities from CSV", "",
            "CSV files (*.csv);;Text files (*.txt *.tsv);;All Files (*.*)")
        if not fname:
            return

        # Read CSV
        try:
            # Try comma first, then tab
            raw = np.genfromtxt(fname, delimiter=',', skip_header=1,
                                filling_values=np.nan)
            if raw.ndim == 1 or raw.shape[1] < 7:
                raw = np.genfromtxt(fname, delimiter='\t', skip_header=1,
                                    filling_values=np.nan)
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            if raw.shape[1] < 7:
                QMessageBox.warning(self, "Import Error",
                    "CSV must have at least 7 columns:\n"
                    "Depth, Vp_H, Vs_H, Vp_V, Vs_V, Vp_45, Vs_45")
                return
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Failed to read CSV:\n{e}")
            return

        csv_depths = raw[:, 0]
        csv_vp_h   = raw[:, 1]
        csv_vs_h   = raw[:, 2]
        csv_vp_v   = raw[:, 3]
        csv_vs_v   = raw[:, 4]
        csv_vp_45  = raw[:, 5]
        csv_vs_45  = raw[:, 6]
        n_csv = len(csv_depths)

        # Get transducer distances
        try:
            dlength = float(self.vh_distance_text.text())
            dlength45 = float(self.deg45_distance_text.text())
        except (ValueError, TypeError):
            dlength = self.data['Settings']['Experiment']['Values'][0]
            dlength45 = self.data['Settings']['Experiment']['Values'][1]
        self.data['Settings']['Experiment']['Values'] = [dlength, dlength45]

        def vel_to_p_time(vel, dist):
            """Back-calculate P arrival time from velocity."""
            if np.isfinite(vel) and vel > 0:
                return (dist / 12.0) / vel + 0.599e-6
            return -1.0

        def vel_to_s_time(vel, dist):
            """Back-calculate S arrival time from velocity."""
            if np.isfinite(vel) and vel > 0:
                return (dist / 12.0) / vel + 1e-7
            return -1.0

        def clean_vel(v):
            """Return velocity or -1 if invalid."""
            if np.isfinite(v) and v > 0:
                return v
            return -1.0

        # Check if session already loaded (waveforms available)
        has_waveforms = (self.data['Waveforms']['Horizontal']['Depth'] is not None and
                         len(self.data['Waveforms']['Horizontal']['Depth']) > 0)

        if has_waveforms:
            # Update existing session: match CSV depths to loaded depths
            existing_depths = self.data['Waveforms']['Horizontal']['Depth']
            matched = 0
            unmatched = 0

            for i in range(n_csv):
                cd = csv_depths[i]
                if np.isnan(cd):
                    continue

                # Find nearest existing depth (within 0.1 ft tolerance)
                idx = int(np.argmin(np.abs(existing_depths - cd)))
                if abs(existing_depths[idx] - cd) > 0.1:
                    unmatched += 1
                    continue

                # Update velocities
                for orient, vp_val, vs_val, dist in [
                    ('Horizontal',   csv_vp_h[i],  csv_vs_h[i],  dlength),
                    ('Vertical',     csv_vp_v[i],  csv_vs_v[i],  dlength),
                    ('FortyFiveDeg', csv_vp_45[i], csv_vs_45[i], dlength45),
                ]:
                    vel = self.data['Output']['Velocity'][orient]['Values']
                    arr = self.data['Output']['ArrivalTime'][orient]['Values']
                    if vel is not None and idx < len(vel):
                        vel[idx, 1] = clean_vel(vp_val)
                        vel[idx, 3] = clean_vel(vs_val)
                    if arr is not None and idx < len(arr):
                        arr[idx, 1] = vel_to_p_time(vp_val, dist)
                        arr[idx, 2] = vel_to_s_time(vs_val, dist)

                matched += 1

            self.plot_velocity()
            dp = self._get_depth_position()
            if dp is not None:
                self._navigate_waveform(0)

            msg = f"Updated {matched} depths from CSV."
            if unmatched > 0:
                msg += f" ({unmatched} CSV depths had no match within 0.1 ft.)"
            self.statusBar().showMessage(msg)
            QMessageBox.information(self, "Import Complete", msg)

        else:
            # No existing session: create velocity/arrival time arrays from CSV
            self.data = initialize_data()
            self.data['Settings']['Experiment']['Values'] = [dlength, dlength45]

            for orient, vp_col, vs_col, dist in [
                ('Horizontal',   csv_vp_h,  csv_vs_h,  dlength),
                ('Vertical',     csv_vp_v,  csv_vs_v,  dlength),
                ('FortyFiveDeg', csv_vp_45, csv_vs_45, dlength45),
            ]:
                vel_arr = np.column_stack([
                    csv_depths,
                    np.array([clean_vel(v) for v in vp_col]),
                    csv_depths,
                    np.array([clean_vel(v) for v in vs_col]),
                ])
                at_arr = np.column_stack([
                    csv_depths,
                    np.array([vel_to_p_time(v, dist) for v in vp_col]),
                    np.array([vel_to_s_time(v, dist) for v in vs_col]),
                ])
                self.data['Output']['Velocity'][orient]['Values'] = vel_arr
                self.data['Output']['ArrivalTime'][orient]['Values'] = at_arr

            # Create empty waveform depth arrays so navigation shows depth info
            for orient in ['Horizontal', 'Vertical', 'FortyFiveDeg']:
                self.data['Waveforms'][orient]['Depth'] = csv_depths.copy()

            self.data = data_depth_sort(self.data)

            vel_h = self.data['Output']['Velocity']['Horizontal']['Values']
            if vel_h is not None and len(vel_h) > 0:
                self.depth_text.setText(f"{vel_h[0, 0]:.1f}")

            self.plot_velocity()
            self.statusBar().showMessage(
                f"Imported {n_csv} depths from CSV (velocities only, no waveforms).")
            QMessageBox.information(self, "Import Complete",
                f"Imported {n_csv} depth points from CSV.\n\n"
                "Velocity plot and QC flags are active.\n"
                "Waveforms are not available (no raw data loaded).\n\n"
                "To see waveforms with these velocities, load a saved session "
                "first, then import the CSV to update it.")

    def _load_mat_file(self, fname):
        """Load a previously saved MATLAB .mat file."""
        try:
            mat = loadmat(fname, squeeze_me=True, struct_as_record=False)
            if 'Data' in mat:
                mdata = mat['Data']
                self.data = initialize_data()
                self._extract_mat_struct(mdata)
                self.data = data_depth_sort(self.data)
                self._after_load()
            else:
                QMessageBox.warning(self, "Load Error",
                    "MAT file does not contain 'Data' variable.\n"
                    "Keys: " + str([k for k in mat if not k.startswith('_')]))
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load .mat:\n{e}")

    def _extract_mat_struct(self, mdata):
        """Extract fields from MATLAB struct into Python data dict."""
        try:
            for orient in ['Horizontal', 'Vertical', 'FortyFiveDeg']:
                wf = getattr(mdata.Waveforms, orient, None)
                if wf is not None:
                    for attr in ['Time', 'Amplitude']:
                        v = getattr(wf, attr, None)
                        if v is not None:
                            self.data['Waveforms'][orient][attr] = np.atleast_2d(v)
                    d = getattr(wf, 'Depth', None)
                    if d is not None:
                        self.data['Waveforms'][orient]['Depth'] = np.atleast_1d(d)

            for orient in ['Horizontal', 'Vertical', 'FortyFiveDeg']:
                for cat in ['Velocity', 'ArrivalTime']:
                    obj = getattr(getattr(mdata.Output, cat), orient, None)
                    if obj is not None:
                        v = np.atleast_2d(getattr(obj, 'Values', None))
                        if v is not None:
                            self.data['Output'][cat][orient]['Values'] = v

            for logname in ['DTCO', 'DTSM', 'HRA', 'CoreLogger', 'Density']:
                log = getattr(mdata.Logs, logname, None)
                if log is not None:
                    v = np.atleast_2d(getattr(log, 'Values', None))
                    if v is not None:
                        self.data['Logs'][logname]['Values'] = v

            exp = getattr(mdata.Settings, 'Experiment', None)
            if exp is not None:
                vals = np.atleast_1d(getattr(exp, 'Values', None))
                if vals is not None and len(vals) >= 2:
                    self.data['Settings']['Experiment']['Values'] = [float(vals[0]), float(vals[1])]

            fp = getattr(mdata.Settings, 'FilePaths', None)
            if fp is not None:
                self.data['Settings']['FilePaths']['Pathname'] = str(getattr(fp, 'Pathname', ''))
        except Exception as e:
            print(f"Warning: Partial MAT extraction: {e}")

    def _load_raw_data(self, pathname, logfile):
        """Load raw ultrasonic data from tab-delimited files."""
        parent_dir = str(Path(pathname).parent)
        folders = [f for f in os.listdir(parent_dir)
                   if os.path.isdir(os.path.join(parent_dir, f))]
        folders = natsorted(folders)

        depth_h, amp_h, time_h, tech_h = [], [], [], []
        depth_v, amp_v, time_v, tech_v = [], [], [], []
        depth_f, amp_f, time_f, tech_f = [], [], [], []

        progress = QProgressDialog("Loading waveform files...", "Cancel",
                                   0, len(folders), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.show()

        for fi, folder in enumerate(folders):
            progress.setValue(fi)
            if progress.wasCanceled():
                return

            folder_path = os.path.join(parent_dir, folder)
            files = natsorted([f for f in os.listdir(folder_path)
                               if os.path.isfile(os.path.join(folder_path, f))])

            for fls in files:
                filepath = os.path.join(folder_path, fls)
                try:
                    if len(fls) < 5:
                        continue
                    orientation = fls[4]

                    with open(filepath, 'r') as fh:
                        lines = fh.readlines()

                    depth_val = float(lines[2].strip().split('\t')[1])
                    tech_p = float(lines[11].strip().split('\t')[1])
                    tech_s = float(lines[12].strip().split('\t')[1])

                    amp_data = []
                    for li in range(15, min(10015, len(lines))):
                        parts = lines[li].strip().split('\t')
                        if parts:
                            amp_data.append(float(parts[0]))
                    amp_data = np.array(amp_data)
                    time_data = np.linspace(-1e-6, -1e-6 + 2e-5, len(amp_data))

                    if orientation == '1':
                        depth_v.append(depth_val); amp_v.append(amp_data)
                        time_v.append(time_data); tech_v.append([tech_p, tech_s])
                    elif orientation == '2':
                        depth_f.append(depth_val); amp_f.append(amp_data)
                        time_f.append(time_data); tech_f.append([tech_p, tech_s])
                    elif orientation == '3':
                        depth_h.append(depth_val); amp_h.append(amp_data)
                        time_h.append(time_data); tech_h.append([tech_p, tech_s])
                    else:
                        print(f"Warning: Unknown orientation '{orientation}' in {fls}")
                except Exception as e:
                    print(f"Error reading {filepath}: {e}")

        progress.setValue(len(folders))
        progress.close()

        if not depth_h or not depth_v or not depth_f:
            QMessageBox.warning(self, "Load Error",
                                "Could not find data for all three orientations.")
            return

        def sort_by_depth(depths, amps, times, techs):
            depths = np.array(depths)
            idx = np.argsort(depths)
            return (depths[idx], np.array(amps)[idx].T, np.array(times)[idx].T,
                    np.array(techs)[idx])

        depth_h, amp_h, time_h, tech_h = sort_by_depth(depth_h, amp_h, time_h, tech_h)
        depth_v, amp_v, time_v, tech_v = sort_by_depth(depth_v, amp_v, time_v, tech_v)
        depth_f, amp_f, time_f, tech_f = sort_by_depth(depth_f, amp_f, time_f, tech_f)

        # Two-step intersect matching MATLAB exactly:
        #   [Depth,indh,indf] = intersect(DepthhSort, DepthfSort);
        #   [Depth,indh2,indv] = intersect(Depth, DepthvSort);
        # intersect returns one index per unique common depth (handles duplicates)

        # Step 1: intersect H and F
        _, indh, indf = np.intersect1d(depth_h, depth_f, return_indices=True)
        depth_h = depth_h[indh]; amp_h = amp_h[:, indh]; time_h = time_h[:, indh]; tech_h = tech_h[indh]
        depth_f = depth_f[indf]; amp_f = amp_f[:, indf]; time_f = time_f[:, indf]; tech_f = tech_f[indf]

        # Step 2: intersect result with V (and re-filter H and F with same indices)
        common_depths, indh2, indv = np.intersect1d(depth_h, depth_v, return_indices=True)
        depth_v = depth_v[indv]; amp_v = amp_v[:, indv]; time_v = time_v[:, indv]; tech_v = tech_v[indv]
        depth_h = depth_h[indh2]; amp_h = amp_h[:, indh2]; time_h = time_h[:, indh2]; tech_h = tech_h[indh2]
        depth_f = depth_f[indh2]; amp_f = amp_f[:, indh2]; time_f = time_f[:, indh2]; tech_f = tech_f[indh2]

        # DC removal
        def remove_dc(amp_arr, time_arr):
            corrected = np.zeros_like(amp_arr)
            for i in range(amp_arr.shape[1]):
                idx_2us = np.argmin(np.abs(time_arr[:, i] - 2e-6))
                dc = np.mean(amp_arr[:idx_2us, i])
                corrected[:, i] = amp_arr[:, i] - dc
            return corrected

        amp_h_dc = remove_dc(amp_h, time_h)
        amp_v_dc = remove_dc(amp_v, time_v)
        amp_f_dc = remove_dc(amp_f, time_f)

        # Butterworth filter
        b_coef, a_coef = butter(8, 0.05, btype='low')

        def apply_filter(amp_dc):
            filt = np.zeros_like(amp_dc)
            for i in range(amp_dc.shape[1]):
                filt[:, i] = filtfilt(b_coef, a_coef, amp_dc[:, i])
            return filt

        filt_h = apply_filter(amp_h_dc)
        filt_v = apply_filter(amp_v_dc)
        filt_f = apply_filter(amp_f_dc)

        if self.user_picks_check.isChecked():
            p_h, s_h = tech_h[:, 0], tech_h[:, 1]
            p_v, s_v = tech_v[:, 0], tech_v[:, 1]
            p_f, s_f = tech_f[:, 0], tech_f[:, 1]
        else:
            p_h, s_h = self._auto_pick(filt_h, time_h)
            p_v, s_v = self._auto_pick(filt_v, time_v)
            p_f, s_f = self._auto_pick(filt_f, time_f)

        dlength = float(self.vh_distance_text.text())
        dlength45 = float(self.deg45_distance_text.text())
        self.data['Settings']['Experiment']['Values'] = [dlength, dlength45]

        def calc_vel(p_t, s_t, dist):
            with np.errstate(divide='ignore', invalid='ignore'):
                vp = (dist / 12.0) / (p_t - 0.599e-6)
                vs = (dist / 12.0) / (s_t - 1e-7)
            return vp, vs

        vp_h, vs_h = calc_vel(p_h, s_h, dlength)
        vp_v, vs_v = calc_vel(p_v, s_v, dlength)
        vp_f, vs_f = calc_vel(p_f, s_f, dlength45)

        for orient, d, pt, st in [('Horizontal', common_depths, p_h, s_h),
                                    ('Vertical', common_depths, p_v, s_v),
                                    ('FortyFiveDeg', common_depths, p_f, s_f)]:
            self.data['Output']['ArrivalTime'][orient]['Values'] = np.column_stack([d, pt, st])

        for orient, d, vp, vs in [('Horizontal', common_depths, vp_h, vs_h),
                                    ('Vertical', common_depths, vp_v, vs_v),
                                    ('FortyFiveDeg', common_depths, vp_f, vs_f)]:
            self.data['Output']['Velocity'][orient]['Values'] = np.column_stack([d, vp, d, vs])

        self.data['Waveforms']['Horizontal'] = {
            'Time': time_h, 'Amplitude': filt_h, 'Depth': common_depths.copy()}
        self.data['Waveforms']['Vertical'] = {
            'Time': time_v, 'Amplitude': filt_v, 'Depth': common_depths.copy()}
        self.data['Waveforms']['FortyFiveDeg'] = {
            'Time': time_f, 'Amplitude': filt_f, 'Depth': common_depths.copy()}

        # Load log data — stored as velocity (ft/sec), NOT slowness
        try:
            if logfile.endswith('.xlsx') and HAS_OPENPYXL:
                wb = openpyxl.load_workbook(logfile, data_only=True)
                ws = wb.active
                log_data = []
                for row in ws.iter_rows(values_only=True):
                    if row[0] is not None:
                        try:
                            log_data.append([float(x) if x is not None else -9999 for x in row])
                        except (ValueError, TypeError):
                            continue
                log_data = np.array(log_data)
            else:
                log_data = np.loadtxt(logfile, delimiter='\t')

            if log_data.shape[1] >= 7:
                dl = log_data[:, 0]
                self.data['Logs']['HRA']['Values'] = np.column_stack([dl, log_data[:, 1]])
                self.data['Logs']['Density']['Values'] = np.column_stack([dl, log_data[:, 2]])
                self.data['Logs']['DTCO']['Values'] = np.column_stack([dl, log_data[:, 3]])
                self.data['Logs']['DTSM']['Values'] = np.column_stack([dl, log_data[:, 4], log_data[:, 5]])
                self.data['Logs']['CoreLogger']['Values'] = np.column_stack([dl, log_data[:, 6]])

                for logname in ['DTCO', 'DTSM', 'HRA', 'CoreLogger', 'Density']:
                    vals = self.data['Logs'][logname]['Values']
                    if vals is not None:
                        self.data['Logs'][logname]['Values'] = vals[~np.any(vals < 0, axis=1)]
        except Exception as e:
            print(f"Warning: Could not load log data: {e}")

        self.data = data_depth_sort(self.data)
        self._after_load()

    def _auto_pick(self, filt_amp, time_arr):
        """Auto-pick P and S arrivals. Mirrors MATLAB auto-picking logic."""
        n = filt_amp.shape[1]
        p_times, s_times = np.zeros(n), np.zeros(n)

        for i in range(n):
            t = time_arr[:, i]
            sig = filt_amp[:, i]
            i3 = np.argmin(np.abs(t - 3e-6))
            i10 = np.argmin(np.abs(t - 10e-6))
            tw, sw = t[i3:i10], sig[i3:i10]
            peaks, _ = find_peaks(sw, prominence=0.005)

            if len(peaks) > 1:
                pt, pa = tw[peaks], sw[peaks]
                if pa[0] < 2.5:
                    if pt[0] < 3e-6 and pt[1] > 3e-6:
                        p_times[i] = pt[1]
                        s_times[i] = pt[2] if len(peaks) > 2 else 0
                    else:
                        p_times[i] = pt[0]
                        s_times[i] = pt[2] if len(peaks) > 2 else pt[1]
                else:
                    p_times[i] = 0
                    s_times[i] = pt[0]

        return p_times, s_times

    def _after_load(self):
        exp = self.data['Settings']['Experiment']['Values']
        self.vh_distance_text.setText(str(exp[0]))
        self.deg45_distance_text.setText(str(exp[1]))

        vel_h = self.data['Output']['Velocity']['Horizontal']['Values']
        if vel_h is not None and len(vel_h) > 0:
            self.depth_text.setText(f"{vel_h[0, 0]:.1f}")

        self.plot_velocity()
        d = self.data['Waveforms']['Horizontal']['Depth']
        n = len(d) if d is not None else 0
        self.statusBar().showMessage(f"Data loaded. {n} depth points.")

        # Prompt for triaxial data if none loaded yet
        if not self.data.get('TXC') and HAS_OPENPYXL:
            reply = QMessageBox.question(
                self, "Triaxial Data",
                "Do you have triaxial (TXC) data to overlay on the velocity plot?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.Yes:
                self.on_load_txc()

    # =========================================================================
    # Save
    # =========================================================================
    @safe_slot
    def on_save(self, _checked=False):
        default_path = self.data['Settings']['FilePaths'].get('Pathname', '')
        fname, _ = QFileDialog.getSaveFileName(
            self, "Save Data", default_path,
            "Pickle files (*.pkl);;All Files (*.*)")
        if fname:
            with open(fname, 'wb') as f:
                pickle.dump(self.data, f)
            self.statusBar().showMessage(f"Saved to {fname}")

    # =========================================================================
    # Export to Excel
    # =========================================================================
    @safe_slot
    def on_export(self, _checked=False):
        """Export processed data to Excel.

        Creates a single sheet with one row per core sample depth:
          Depth, Vp_H, Vs_H, Vp_V, Vs_V, Vp_45, Vs_45,
          P_Time_H, S_Time_H, P_Time_V, S_Time_V, P_Time_45, S_Time_45,
          DTCO, DTSMf, DTSMs, CoreLogger, Density, HRA

        Log data is interpolated to the core sample depths using
        nearest-neighbor lookup so every row aligns.
        Values of -1 (removed picks) are exported as blank cells.
        """
        if not HAS_OPENPYXL:
            QMessageBox.warning(self, "Export Error",
                                "openpyxl is required for Excel export.\n"
                                "Install with: pip install openpyxl")
            return

        vel_h = self.data['Output']['Velocity']['Horizontal']['Values']
        if vel_h is None or len(vel_h) == 0:
            QMessageBox.warning(self, "Export Error", "No data to export.")
            return

        default_path = self.data['Settings']['FilePaths'].get('Pathname', '')
        fname, _ = QFileDialog.getSaveFileName(
            self, "Export to Excel", default_path,
            "Excel files (*.xlsx);;All Files (*.*)")
        if not fname:
            return
        if not fname.endswith('.xlsx'):
            fname += '.xlsx'

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Ultrasonic Results"

        # --- Header row ---
        headers = [
            'Depth (ft)',
            'Vp Horiz (ft/s)', 'Vs Horiz (ft/s)',
            'Vp Vert (ft/s)', 'Vs Vert (ft/s)',
            'Vp 45deg (ft/s)', 'Vs 45deg (ft/s)',
            'P Time Horiz (s)', 'S Time Horiz (s)',
            'P Time Vert (s)', 'S Time Vert (s)',
            'P Time 45deg (s)', 'S Time 45deg (s)',
            'DTCO (ft/s)', 'DTSMf (ft/s)', 'DTSMs (ft/s)',
            'CoreLogger (ft/s)', 'Density (g/cc)', 'HRA',
            # Cij and moduli
            'C11 (psi)', 'C12 (psi)', 'C13 (psi)',
            'C33 (psi)', 'C44 (psi)', 'C66 (psi)',
            'C13 Method',
            'E_V (psi)', 'E_H (psi)',
            'nu_V', 'nu_H', 'nu_HH',
            'Epsilon', 'Gamma', 'Delta',
            'High Quality',
        ]
        for c, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=c, value=h)
            cell.font = openpyxl.styles.Font(bold=True)

        # --- Core sample depths (from Horizontal, all orientations share same depths) ---
        depths = vel_h[:, 0].copy()
        n = len(depths)

        # Gather velocity and arrival time arrays
        vel = {}
        arr = {}
        for orient in ['Horizontal', 'Vertical', 'FortyFiveDeg']:
            vel[orient] = self.data['Output']['Velocity'][orient]['Values']
            arr[orient] = self.data['Output']['ArrivalTime'][orient]['Values']

        # Interpolate log data to core depths (nearest neighbor)
        def interp_log_to_depths(log_vals, core_depths, val_col=1):
            """Find nearest log value at each core depth."""
            if log_vals is None or len(log_vals) == 0:
                return np.full(len(core_depths), np.nan)
            log_depths = log_vals[:, 0]
            result = np.full(len(core_depths), np.nan)
            for i, cd in enumerate(core_depths):
                idx = np.argmin(np.abs(log_depths - cd))
                # Only use if within 0.5 ft of core depth
                if abs(log_depths[idx] - cd) <= 0.5:
                    result[i] = log_vals[idx, val_col]
            return result

        dtco_at_depth = interp_log_to_depths(
            self.data['Logs']['DTCO']['Values'], depths)
        cl_at_depth = interp_log_to_depths(
            self.data['Logs']['CoreLogger']['Values'], depths)
        density_at_depth = interp_log_to_depths(
            self.data['Logs']['Density']['Values'], depths)

        dtsm_vals = self.data['Logs']['DTSM']['Values']
        dtsmf_at_depth = interp_log_to_depths(dtsm_vals, depths, val_col=1)
        dtsms_at_depth = interp_log_to_depths(
            dtsm_vals, depths, val_col=2) if (
                dtsm_vals is not None and dtsm_vals.shape[1] >= 3) else (
                    np.full(n, np.nan))

        hra_at_depth = interp_log_to_depths(
            self.data['Logs']['HRA']['Values'], depths)

        # --- Write rows ---
        def clean(val):
            """Return None for invalid values (-1, NaN, Inf) so Excel shows blank."""
            if val is None:
                return None
            try:
                v = float(val)
                if v <= 0 or not np.isfinite(v):
                    return None
                return v
            except (ValueError, TypeError):
                return None

        def clean_time(val):
            """For arrival times: -1 or 0 → blank, else return value."""
            if val is None:
                return None
            try:
                v = float(val)
                if v <= 0 or not np.isfinite(v):
                    return None
                return v
            except (ValueError, TypeError):
                return None

        def clean_hra(val):
            """HRA is an integer code, not a velocity."""
            if val is None or np.isnan(val):
                return None
            return int(val)

        for i in range(n):
            row = i + 2  # row 1 is header

            # Get velocities for Cij computation
            Vp_H_i = clean(vel['Horizontal'][i, 1]) if vel['Horizontal'] is not None else None
            Vs_H_i = clean(vel['Horizontal'][i, 3]) if vel['Horizontal'] is not None else None
            Vp_V_i = clean(vel['Vertical'][i, 1]) if vel['Vertical'] is not None else None
            Vs_V_i = clean(vel['Vertical'][i, 3]) if vel['Vertical'] is not None else None
            Vp_45_i = clean(vel['FortyFiveDeg'][i, 1]) if vel['FortyFiveDeg'] is not None else None
            Vs_45_i = clean(vel['FortyFiveDeg'][i, 3]) if vel['FortyFiveDeg'] is not None else None

            # Compute Cij and moduli
            rho_i = density_at_depth[i] if np.isfinite(density_at_depth[i]) else DEFAULT_DENSITY
            c13_mode = self._get_c13_mode()
            cij_result = compute_all_at_depth(
                Vp_H_i or 0, Vs_H_i or 0, Vp_V_i or 0, Vs_V_i or 0,
                Vp_45_i or 0, rho_i,
                Vs_45=Vs_45_i if Vs_45_i and Vs_45_i > 0 else None,
                c13_mode=c13_mode)

            if cij_result is not None:
                cij = cij_result['cij']
                mod = cij_result['moduli']
                thom = cij_result['thomsen']
                cij_cols = [
                    cij['C11'], cij['C12'], cij['C13'],
                    cij['C33'], cij['C44'], cij['C66'],
                    cij['c13_method'],
                    mod['E_V'], mod['E_H'],
                    mod['nu_V'], mod['nu_H'], mod['nu_HH'],
                    thom['epsilon'], thom['gamma'], thom['delta'],
                ]
            else:
                cij_cols = [None] * 15

            row_data = [
                depths[i],
                # Velocities
                Vp_H_i, Vs_H_i, Vp_V_i, Vs_V_i, Vp_45_i, Vs_45_i,
                # Arrival times
                clean_time(arr['Horizontal'][i, 1]) if arr['Horizontal'] is not None else None,
                clean_time(arr['Horizontal'][i, 2]) if arr['Horizontal'] is not None else None,
                clean_time(arr['Vertical'][i, 1]) if arr['Vertical'] is not None else None,
                clean_time(arr['Vertical'][i, 2]) if arr['Vertical'] is not None else None,
                clean_time(arr['FortyFiveDeg'][i, 1]) if arr['FortyFiveDeg'] is not None else None,
                clean_time(arr['FortyFiveDeg'][i, 2]) if arr['FortyFiveDeg'] is not None else None,
                # Logs at core depths
                clean(dtco_at_depth[i]),
                clean(dtsmf_at_depth[i]),
                clean(dtsms_at_depth[i]),
                clean(cl_at_depth[i]),
                clean(density_at_depth[i]),
                clean_hra(hra_at_depth[i]),
                # Cij, moduli, Thomsen
            ] + cij_cols + [
                # High Quality flag
                'Yes' if depths[i] in self.data.get('HQ_Depths', []) else None,
            ]

            for c, val in enumerate(row_data, 1):
                ws.cell(row=row, column=c, value=val)

        # Auto-fit column widths
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 22)

        # --- TXC Sheet (if triaxial data loaded) ---
        txc = self.data.get('TXC')
        txc_count = 0
        if txc:
            ws_txc = wb.create_sheet("Triaxial")
            txc_headers = [
                'Depth (ft)', 'HRA', 'Orientation', 'Density (g/cc)',
                'Pc (psi)', 'YM (psi)', 'PR1', 'PR2',
                'Vp (ft/s)', 'Vs1 (ft/s)', 'Vs2 (ft/s)',
            ]
            for c, h in enumerate(txc_headers, 1):
                cell = ws_txc.cell(row=1, column=c, value=h)
                cell.font = openpyxl.styles.Font(bold=True)

            for i, s in enumerate(txc):
                row = i + 2
                vals = [
                    s['depth'], s['hra_name'], s['orientation'],
                    s.get('density'), s.get('pc'), s.get('ym'),
                    s.get('pr1'), s.get('pr2'),
                    s.get('vp'), s.get('vs1'), s.get('vs2'),
                ]
                for c, val in enumerate(vals, 1):
                    ws_txc.cell(row=row, column=c, value=val)
                txc_count = i + 1

            for col in ws_txc.columns:
                max_len = max(len(str(cell.value or '')) for cell in col)
                ws_txc.column_dimensions[col[0].column_letter].width = min(max_len + 3, 22)

        wb.save(fname)
        msg = f"Exported {n} slab rows"
        if txc_count:
            msg += f" + {txc_count} triaxial samples"
        msg += f" to {fname}"
        self.statusBar().showMessage(msg)
        QMessageBox.information(self, "Export Complete", msg)

    # =========================================================================
    # Load Triaxial (TXC) Data
    # =========================================================================
    @safe_slot
    def on_load_txc(self, _checked=False):
        """Load triaxial compression test data from an Excel file.

        Expected format (one header row, one units row, then data):
            Col A: Well
            Col B: SampleID
            Col C: CD (depth in ft)
            Col D: Formation
            Col E: HRA (name string, e.g., "Olive0", "Red7")
            Col F: Orientation ("Horizontal" or "Vertical")
            Col G: Density (g/cc)
            Col H: Pc (confining pressure, psi)
            Col I: EP_YM (Young's Modulus, psi)
            Col J: EP_PR1 (Poisson's Ratio 1)
            Col K: EP_PR2 (Poisson's Ratio 2)
            Col L: EP_Vp (ft/s)
            Col M: EP_Vs1 (ft/s)
            Col N: EP_Vs2 (ft/s)
        """
        if not HAS_OPENPYXL:
            QMessageBox.warning(self, "Load Error",
                                "openpyxl is required. Install with: pip install openpyxl")
            return

        default_path = self.data['Settings']['FilePaths'].get('Pathname', '')
        fname, _ = QFileDialog.getOpenFileName(
            self, "Select Triaxial (TXC) Data File", default_path,
            "Excel files (*.xlsx);;All Files (*.*)")
        if not fname:
            return

        self._parse_txc_file(fname)

    def _parse_txc_file(self, fname):
        """Parse triaxial Excel file into a list of sample dicts."""
        wb = openpyxl.load_workbook(fname, data_only=True)
        ws = wb.active

        txc_data = []
        for row in range(3, ws.max_row + 1):  # skip header + units rows
            depth = ws.cell(row, 3).value       # Col C: CD (ft)
            hra_name = ws.cell(row, 5).value     # Col E: HRA name
            orient = ws.cell(row, 6).value       # Col F: Orientation
            density = ws.cell(row, 7).value      # Col G: Density
            pc = ws.cell(row, 8).value           # Col H: Confining pressure
            ym = ws.cell(row, 9).value           # Col I: Young's Modulus
            pr1 = ws.cell(row, 10).value         # Col J: PR1
            pr2 = ws.cell(row, 11).value         # Col K: PR2
            vp = ws.cell(row, 12).value          # Col L: Vp
            vs1 = ws.cell(row, 13).value         # Col M: Vs1
            vs2 = ws.cell(row, 14).value         # Col N: Vs2

            if depth is None or vp is None:
                continue

            # Get HRA color from name
            hra_color = get_hra_color(hra_name) if hra_name else (0.5, 0.5, 0.5)

            txc_data.append({
                'depth': float(depth),
                'hra_name': str(hra_name) if hra_name else '',
                'orientation': str(orient) if orient else '',
                'density': float(density) if density else None,
                'pc': float(pc) if pc else None,
                'ym': float(ym) if ym else None,
                'pr1': float(pr1) if pr1 else None,
                'pr2': float(pr2) if pr2 else None,
                'vp': float(vp),
                'vs1': float(vs1) if vs1 else None,
                'vs2': float(vs2) if vs2 else None,
                'hra_color': hra_color,
            })

        self.data['TXC'] = txc_data
        self.plot_velocity()
        self.statusBar().showMessage(
            f"Loaded {len(txc_data)} triaxial samples from {os.path.basename(fname)}")

    # =========================================================================
    # Plot Velocity (mirrors fcn_Plot_Velocity.m + TXC overlay)
    # =========================================================================
    @safe_slot
    def on_update(self, _checked=False):
        self.plot_velocity()

    @safe_slot
    def plot_velocity(self):
        """Plot velocity vs depth.

        Key MATLAB behaviors reproduced:
        - Only plots where velocity > 0 (removed points are -1)
        - Log data is already ft/sec, plotted directly
        - Vs/Vp Horiz = blue, Vert = green, 45deg = red
        - DTCO = cyan, DTSMf = cyan, DTSMs = black, CoreLogger = black
        - xlim = [5000, 25000], ylim = [first_depth, last_depth]
        - Current location = red dashed line
        """
        ax = self.vel_ax
        ax.clear()
        ax.set_xlabel("Velocity (ft/sec)", fontweight='bold', fontsize=12)
        ax.set_ylabel("Depth (ft)", fontweight='bold', fontsize=12)
        ax.invert_yaxis()
        ax.grid(True, which='both', alpha=0.3, linestyle='-', linewidth=0.5)
        ax.yaxis.set_major_formatter(lambda x, pos: f'{x:.2f}')
        ax.xaxis.set_major_formatter(lambda x, pos: f'{x:.0f}')

        legend = []

        # Measured velocities: plot only where value > 0
        vel_checks = [
            (self.vs_horiz_check, 'Horizontal', 3, 2, 'bo-', 'Vs Horiz.'),
            (self.vp_horiz_check, 'Horizontal', 1, 0, 'bo-', 'Vp Horiz.'),
            (self.vs_vert_check,  'Vertical',   3, 2, 'go-', 'Vs Vert.'),
            (self.vp_vert_check,  'Vertical',   1, 0, 'go-', 'Vp Vert.'),
            (self.vs_45deg_check, 'FortyFiveDeg', 3, 2, 'ro-', 'Vs 45 deg'),
            (self.vp_45deg_check, 'FortyFiveDeg', 1, 0, 'ro-', 'Vp 45 deg'),
        ]

        for check, orient, vcol, dcol, fmt, label in vel_checks:
            if check.isChecked():
                vel = self.data['Output']['Velocity'][orient]['Values']
                if vel is not None:
                    x, y = vel[:, vcol], vel[:, dcol]
                    m = x > 0
                    if np.any(m):
                        ax.plot(x[m], y[m], fmt, markersize=4, linewidth=0.8)
                        legend.append(label)

        # DTCO (cyan) — already ft/sec
        if self.vp_dtco_check.isChecked():
            dtco = self.data['Logs']['DTCO']['Values']
            if dtco is not None and len(dtco) > 0:
                ax.plot(dtco[:, 1], dtco[:, 0], 'c-', linewidth=0.8)
                legend.append('DTCO')

        # DTSM fast=red, slow=black — already ft/sec
        if self.vs_dtsm_check.isChecked():
            dtsm = self.data['Logs']['DTSM']['Values']
            if dtsm is not None and len(dtsm) > 0:
                ax.plot(dtsm[:, 1], dtsm[:, 0], color='purple', linewidth=0.8)
                legend.append('DTSMf')
                if dtsm.shape[1] >= 3:
                    ax.plot(dtsm[:, 2], dtsm[:, 0], color='purple', linewidth=0.8, linestyle='--')
                    legend.append('DTSMs')

        # CoreLogger (black) — already ft/sec
        if self.vp_corelogger_check.isChecked():
            cl = self.data['Logs']['CoreLogger']['Values']
            if cl is not None and len(cl) > 0:
                ax.plot(cl[:, 1], cl[:, 0], 'k-', linewidth=0.8)
                legend.append('CoreLogger')

        # Triaxial (TXC) data — markers colored by HRA
        txc = self.data.get('TXC')
        if txc:
            show_vp = self.txc_vp_check.isChecked()
            show_vs = self.txc_vs_check.isChecked()
            added_txc_legend = {'Vp': False, 'Vs': False}

            for s in txc:
                c = s['hra_color']
                edgecolor = 'black'
                orient = s.get('orientation', '')
                marker = '^' if 'Vert' in orient else 'D'  # triangle=Vert, diamond=Horiz
                ms = 7

                if show_vp and s.get('vp') and s['vp'] > 0:
                    ax.plot(s['vp'], s['depth'], marker, color=c,
                            markeredgecolor=edgecolor, markeredgewidth=0.5,
                            markersize=ms, zorder=5)
                    if not added_txc_legend['Vp']:
                        legend.append('TXC Vp (◆H ▲V)')
                        added_txc_legend['Vp'] = True

                if show_vs:
                    for vs_key in ['vs1', 'vs2']:
                        vs_val = s.get(vs_key)
                        if vs_val and vs_val > 0:
                            ax.plot(vs_val, s['depth'], marker, color=c,
                                    markeredgecolor=edgecolor, markeredgewidth=0.5,
                                    markersize=ms-1, zorder=5)
                    if not added_txc_legend['Vs'] and (s.get('vs1') or s.get('vs2')):
                        legend.append('TXC Vs (◆H ▲V)')
                        added_txc_legend['Vs'] = True

        # Current location red dashed line
        try:
            cd = float(self.depth_text.text())
            xl = ax.get_xlim()
            ax.plot(xl, [cd, cd], 'r--', linewidth=1.5)
            legend.append('Current Location')
        except (ValueError, TypeError):
            pass

        if legend:
            ax.legend(legend, loc='upper right', fontsize=7)

        # Default axis limits
        vel_h = self.data['Output']['Velocity']['Horizontal']['Values']
        if vel_h is not None and len(vel_h) > 0:
            ax.set_ylim(vel_h[-1, 0], vel_h[0, 0])
        ax.set_xlim(0.5e4, 2.5e4)

        self.data['LegendString'] = legend
        self.vel_figure.subplots_adjust(top=0.97, bottom=0.07, left=0.15, right=0.95)
        self.vel_canvas.draw()

    # =========================================================================
    # Waveform Navigation (mirrors fcn_Plot_Waveform.m)
    # =========================================================================
    @safe_slot
    def on_next(self, _checked=False):
        self._navigate_waveform(1)

    @safe_slot
    def on_previous(self, _checked=False):
        self._navigate_waveform(-1)

    @safe_slot
    def _navigate_waveform(self, shift):
        """Navigate and plot waveforms with draggable P/S markers.

        MATLAB behavior:
        - Plots waveform with draggable datatip markers at P and S positions
        - User can drag markers along waveform to adjust picks
        - P marker = blue square, S marker = red circle
        - xlim = [-1, XLim_Max]
        - ylim = [-1.5*ybounds, 1.5*ybounds] where ybounds = max(|S_amp|, 0.1)
        - Auto ylim on velocity: [depth-5, depth+5]
        """
        wf_h = self.data['Waveforms']['Horizontal']
        if wf_h['Depth'] is None or len(wf_h['Depth']) == 0:
            self.statusBar().showMessage("No waveform data loaded.")
            return

        depths = wf_h['Depth']
        n_depths = len(depths)

        try:
            user_depth = float(self.depth_text.text())
        except (ValueError, TypeError):
            self.statusBar().showMessage("Enter a depth value first.")
            return

        dp = int(np.argmin(np.abs(depths - user_depth)))

        # Bounds check then shift (MATLAB pattern)
        if shift == 1:
            if dp < n_depths - 1:
                dp += 1
        elif shift == -1:
            if dp > 0:
                dp -= 1

        current_depth = depths[dp]
        self.depth_text.setText(str(current_depth))

        try:
            xlim_max = float(self.xlim_text.text())
        except (ValueError, TypeError):
            xlim_max = 15.0

        # Disconnect old draggable markers
        for orient_markers in self._markers.values():
            for m in orient_markers.values():
                m.disconnect()
        self._markers = {}

        orient_info = [
            ('Horizontal', self.wf_h_ax, self.wf_h_canvas, self.wf_h_figure, 'b'),
            ('FortyFiveDeg', self.wf_45_ax, self.wf_45_canvas, self.wf_45_figure, 'r'),
            ('Vertical', self.wf_v_ax, self.wf_v_canvas, self.wf_v_figure, 'g'),
        ]

        for orient, ax, canvas, fig, colr in orient_info:
            ax.clear()
            wf = self.data['Waveforms'][orient]
            arr = self.data['Output']['ArrivalTime'][orient]['Values']

            if (wf['Time'] is not None and wf['Amplitude'] is not None
                    and dp < wf['Time'].shape[1]):

                t_us = wf['Time'][:, dp] * 1e6
                amp = wf['Amplitude'][:, dp]

                # Plot waveform line
                ax.plot(t_us, amp, colr, linewidth=0.7)

                # Create draggable markers for P and S arrivals
                if arr is not None and dp < len(arr):
                    p_sec = arr[dp, 1]
                    s_sec = arr[dp, 2]
                    t_sec = wf['Time'][:, dp]

                    self._markers[orient] = {}

                    # P marker (blue square) — only if valid pick
                    if p_sec > 0:
                        p_marker = DraggableMarker(
                            ax, canvas, t_us, amp,
                            init_time_us=p_sec * 1e6,
                            color='blue', marker='s', label='P')
                        self._markers[orient]['P'] = p_marker

                    # S marker (red circle) — only if valid pick
                    if s_sec > 0:
                        s_marker = DraggableMarker(
                            ax, canvas, t_us, amp,
                            init_time_us=s_sec * 1e6,
                            color='red', marker='o', label='S')
                        self._markers[orient]['S'] = s_marker

                    # ylim based on S-wave amplitude
                    s_idx = np.argmin(np.abs(
                        np.round(t_sec, 8) - np.round(s_sec, 8)))
                    ybounds = max(abs(amp[s_idx]), 0.1)
                    ax.set_ylim(-ybounds * 1.5, ybounds * 1.5)

            ax.set_xlim(-1, xlim_max)
            ax.grid(True, which='both', alpha=0.3)

            titles = {'Horizontal': 'Horizontal', 'FortyFiveDeg': '45 deg',
                      'Vertical': 'Vertical'}
            ax.set_title(titles[orient], fontsize=10, fontweight='bold', loc='left')

            if orient == 'Vertical':
                ax.set_xlabel("Time (\u03bcsec)", fontweight='bold', fontsize=12)
            else:
                ax.set_xticklabels([])

            fig.tight_layout()
            canvas.draw()

        # Update velocity plot
        self.plot_velocity()

        # Auto ylim: zoom velocity plot to [depth-5, depth+5]
        if self.auto_ylim_check.isChecked():
            self.vel_ax.set_ylim(current_depth + 5, current_depth - 5)
            self.vel_figure.subplots_adjust(top=0.97, bottom=0.07, left=0.15, right=0.95)
            self.vel_canvas.draw()

        self.statusBar().showMessage(
            f"Depth: {current_depth:.2f} ft  |  Index: {dp + 1}/{n_depths}  |  "
            "Drag markers to adjust picks, press V to commit")

        # Compute and display QC flags for this depth
        self._update_qc_flags(dp)

        # Sync HQ button to this depth
        self._sync_hq_button(current_depth)

    # =========================================================================
    # Edit Picks — reads draggable marker positions (mirrors fcn_Edit_Picks_Simple.m)
    # =========================================================================
    @safe_slot
    def on_edit_picks(self, _checked=False):
        """Read current draggable marker positions and commit as new picks.

        MATLAB workflow:
        1. User drags datatip markers on waveforms
        2. Presses V (or Edit Picks button)
        3. All cursor positions are read
        4. Each pair is sorted: smaller = P, larger = S
        5. ALL velocities are recalculated

        This method reads the current positions of the draggable markers
        and updates the arrival times and velocities accordingly.
        """
        wf_h = self.data['Waveforms']['Horizontal']
        if wf_h['Depth'] is None or len(wf_h['Depth']) == 0:
            self.statusBar().showMessage("No data loaded.")
            return

        dp = self._get_depth_position()
        if dp is None:
            self.statusBar().showMessage("Enter a depth value first.")
            return

        if not self._markers:
            self.statusBar().showMessage("No markers to read. Navigate to a waveform first.")
            return

        updated = []
        for orient in ['Horizontal', 'FortyFiveDeg', 'Vertical']:
            markers = self._markers.get(orient, {})
            arr = self.data['Output']['ArrivalTime'][orient]['Values']
            if arr is None or dp >= len(arr):
                continue

            # Collect times from whichever markers exist
            times_sec = []
            if 'P' in markers:
                times_sec.append(markers['P'].get_time_sec())
            if 'S' in markers:
                times_sec.append(markers['S'].get_time_sec())

            if len(times_sec) == 2:
                # Sort: smaller = P, larger = S (matches MATLAB)
                times_sec.sort()
                arr[dp, 1] = times_sec[0]  # P arrival
                arr[dp, 2] = times_sec[1]  # S arrival
                updated.append(orient)
            elif len(times_sec) == 1:
                # Only one marker — keep existing value for the missing one
                if 'P' in markers and 'S' not in markers:
                    arr[dp, 1] = times_sec[0]
                elif 'S' in markers and 'P' not in markers:
                    arr[dp, 2] = times_sec[0]
                updated.append(orient)

        # Recalculate ALL velocities (matches MATLAB behavior)
        try:
            dl = float(self.vh_distance_text.text())
            dl45 = float(self.deg45_distance_text.text())
        except (ValueError, TypeError):
            dl = self.data['Settings']['Experiment']['Values'][0]
            dl45 = self.data['Settings']['Experiment']['Values'][1]

        self.data['Settings']['Experiment']['Values'] = [dl, dl45]
        self.data = recalc_all_velocities(self.data)

        # Refresh display
        self._navigate_waveform(0)

        if updated:
            self.statusBar().showMessage(
                f"Picks committed for {', '.join(updated)}. All velocities recalculated.")
        else:
            self.statusBar().showMessage("No marker changes to commit.")

    # =========================================================================
    # Remove Points (mirrors fcn_Remove_P/S_Point.m — sets to -1)
    # =========================================================================
    @safe_slot
    def on_remove_p(self, orient):
        """Remove P arrival and velocity: set to -1."""
        dp = self._get_depth_position()
        if dp is None:
            return
        arr = self.data['Output']['ArrivalTime'][orient]['Values']
        vel = self.data['Output']['Velocity'][orient]['Values']
        if arr is not None and dp < len(arr):
            arr[dp, 1] = -1
        if vel is not None and dp < len(vel):
            vel[dp, 1] = -1
        self.statusBar().showMessage(f"Removed P at depth {self.depth_text.text()} ({orient})")
        self._navigate_waveform(0)

    @safe_slot
    def on_remove_s(self, orient):
        """Remove S arrival and velocity: set to -1."""
        dp = self._get_depth_position()
        if dp is None:
            return
        arr = self.data['Output']['ArrivalTime'][orient]['Values']
        vel = self.data['Output']['Velocity'][orient]['Values']
        if arr is not None and dp < len(arr):
            arr[dp, 2] = -1
        if vel is not None and dp < len(vel):
            vel[dp, 3] = -1
        self.statusBar().showMessage(f"Removed S at depth {self.depth_text.text()} ({orient})")
        self._navigate_waveform(0)

    # =========================================================================
    # Restore Picks — re-add default markers for any removed picks at current depth
    # =========================================================================
    @safe_slot
    def on_restore_pick(self, _checked=False):
        """Restore any removed picks at the current depth.

        Sets removed P arrivals to 5 μs and removed S arrivals to 8 μs,
        then recalculates velocities. This places draggable markers back
        on the waveform so the user can drag them to the correct position.
        """
        dp = self._get_depth_position()
        if dp is None:
            self.statusBar().showMessage("Enter a depth value first.")
            return

        restored = []
        for orient in ['Horizontal', 'FortyFiveDeg', 'Vertical']:
            arr = self.data['Output']['ArrivalTime'][orient]['Values']
            if arr is None or dp >= len(arr):
                continue

            orient_short = {'Horizontal': 'H', 'FortyFiveDeg': '45', 'Vertical': 'V'}[orient]

            # Restore P if removed (-1 or <= 0)
            if arr[dp, 1] <= 0:
                arr[dp, 1] = 5.0e-6  # 5 microseconds
                restored.append(f"P-{orient_short}")

            # Restore S if removed (-1 or <= 0)
            if arr[dp, 2] <= 0:
                arr[dp, 2] = 8.0e-6  # 8 microseconds
                restored.append(f"S-{orient_short}")

        if restored:
            # Recalculate all velocities with the new arrival times
            try:
                dl = float(self.vh_distance_text.text())
                dl45 = float(self.deg45_distance_text.text())
            except (ValueError, TypeError):
                dl = self.data['Settings']['Experiment']['Values'][0]
                dl45 = self.data['Settings']['Experiment']['Values'][1]
            self.data['Settings']['Experiment']['Values'] = [dl, dl45]
            self.data = recalc_all_velocities(self.data)

            self._navigate_waveform(0)
            self.statusBar().showMessage(
                f"Restored {', '.join(restored)} at depth {self.depth_text.text()}. "
                "Drag markers to correct positions, press V to commit.")
        else:
            self.statusBar().showMessage("No removed picks at this depth.")

    # =========================================================================
    # High Quality Flag
    # =========================================================================
    @safe_slot
    def on_toggle_hq(self, checked):
        """Toggle high-quality flag for the current depth."""
        dp = self._get_depth_position()
        if dp is None:
            self.hq_btn.setChecked(False)
            self.statusBar().showMessage("Enter a depth value first.")
            return

        depths = self.data['Waveforms']['Horizontal']['Depth']
        depth = float(depths[dp])

        # Ensure HQ_Depths list exists (backward compat with old pkl files)
        if 'HQ_Depths' not in self.data:
            self.data['HQ_Depths'] = []

        if checked:
            if depth not in self.data['HQ_Depths']:
                self.data['HQ_Depths'].append(depth)
            self.statusBar().showMessage(
                f"\u2605 Depth {depth:.2f} ft flagged as HIGH QUALITY  "
                f"({len(self.data['HQ_Depths'])} total)")
        else:
            if depth in self.data['HQ_Depths']:
                self.data['HQ_Depths'].remove(depth)
            self.statusBar().showMessage(
                f"Depth {depth:.2f} ft HQ flag removed  "
                f"({len(self.data['HQ_Depths'])} remaining)")

    def _sync_hq_button(self, depth):
        """Sync the HQ button checked state to the current depth."""
        hq_list = self.data.get('HQ_Depths', [])
        self.hq_btn.setChecked(float(depth) in hq_list)

    def _get_c13_mode(self):
        """Return the current C13 calculation mode based on the toggle."""
        return 'ps_combined' if self.c13_ps_check.isChecked() else 'christoffel'

    def _on_c13_mode_changed(self, state):
        """Re-run QC flags when C13 method is toggled."""
        dp = self._get_depth_position()
        if dp is not None:
            self._update_qc_flags(dp)


# =============================================================================
# Entry Point
# =============================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = UltrasonicAnalyzer()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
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
    QFileDialog, QProgressDialog, QMessageBox, QSizePolicy
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from scipy.signal import butter, filtfilt, find_peaks
from scipy.io import loadmat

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
# HRA Color Mapping (from fcn_HRA_Plotter.m)
# =============================================================================

_HRA_NAMES = [
    100,101,102,103,104,105,106,107,108,109,
    200,201,202,203,204,205,206,207,208,209,
    300,301,302,303,304,305,306,307,308,309,
    400,401,402,403,404,405,406,407,408,409,
    500,501,502,503,504,505,506,507,508,509,
    600,601,602,603,604,605,606,607,608,609,
    700,701,702,703,704,705,706,707,708,709,
    800,801,802,803,804,805,806,807,808,809,
    900,901,902,903,904,905,906,907,908,909,
]

_HRA_COLORS = np.array([
    [128,0,128],[165,0,165],[191,0,191],[217,0,217],[255,0,255],
    [255,52,255],[255,87,255],[255,122,255],[255,158,255],[255,210,255],
    [0,0,0],[34,34,34],[58,58,58],[81,81,81],[104,104,104],
    [128,128,128],[151,151,151],[174,174,174],[197,197,197],[221,221,221],
    [128,0,0],[141,41,5],[154,82,11],[173,115,58],[192,148,104],
    [207,142,93],[218,139,87],[228,136,80],[239,132,73],[255,128,64],
    [128,128,0],[144,144,34],[156,156,58],[168,168,81],[179,179,104],
    [191,191,128],[203,203,151],[214,214,174],[226,226,197],[238,238,221],
    [255,240,0],[255,255,0],[255,255,58],[255,255,81],[255,255,104],
    [255,255,128],[255,255,151],[255,255,174],[255,255,197],[255,255,221],
    [255,0,0],[255,34,34],[255,58,58],[255,81,81],[255,104,104],
    [255,128,128],[255,151,151],[255,174,174],[255,197,197],[255,221,221],
    [0,100,0],[0,146,0],[0,177,0],[0,208,0],[0,255,0],
    [58,255,58],[104,255,104],[151,255,151],[197,255,197],[221,255,221],
    [0,0,128],[0,0,191],[0,0,255],[58,58,255],[55,112,255],
    [54,149,255],[52,204,255],[32,223,255],[19,236,255],[0,255,255],
    [20,77,107],[51,100,126],[73,117,140],[94,133,154],[115,149,167],
    [137,166,181],[159,182,194],[180,198,207],[201,214,221],[223,231,235],
], dtype=float) / 255.0

HRA_COLOR_MAP = dict(zip(_HRA_NAMES, _HRA_COLORS))


def get_hra_color(hra_num):
    """Get RGB color (0-1 range) for an HRA number."""
    return HRA_COLOR_MAP.get(int(hra_num), (1.0, 1.0, 1.0))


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
# Main GUI Window
# =============================================================================

class UltrasonicAnalyzer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ultrasonic Analyzer v4")
        self.setMinimumSize(1400, 800)

        self.data = initialize_data()
        self._pick_cids = []
        self._pick_clicks = {}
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
        self.load_btn.setMinimumHeight(30)
        self.save_btn.setMinimumHeight(30)
        btn_row.addWidget(self.load_btn)
        btn_row.addWidget(self.save_btn)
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
        left_panel.addWidget(remove_group)

        left_panel.addStretch()

        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setFixedWidth(220)
        main_layout.addWidget(left_widget)

        # ---- Center panel (velocity plot) ----
        self.vel_figure = Figure(figsize=(5, 8))
        self.vel_canvas = FigureCanvas(self.vel_figure)
        self.vel_ax = self.vel_figure.add_subplot(111)
        self.vel_ax.set_xlabel("Velocity (ft/sec)")
        self.vel_ax.set_ylabel("Depth (ft)")
        self.vel_ax.invert_yaxis()
        self.vel_figure.tight_layout()
        main_layout.addWidget(self.vel_canvas, stretch=5)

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

    def _connect_signals(self):
        self.load_btn.clicked.connect(self.on_load)
        self.save_btn.clicked.connect(self.on_save)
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
    # Load
    # =========================================================================
    def on_load(self):
        fname, _ = QFileDialog.getOpenFileName(
            self, "Pick a file to analyze", "",
            "All Supported (*.pkl *.mat *.xlsx);;Pickle files (*.pkl);;"
            "MAT files (*.mat);;Excel files (*.xlsx);;All Files (*.*)")
        if not fname:
            return

        ext = os.path.splitext(fname)[1].lower()

        if ext == '.pkl':
            with open(fname, 'rb') as f:
                self.data = pickle.load(f)
            self.data = data_depth_sort(self.data)
            self._after_load()
            return

        if ext == '.mat':
            self._load_mat_file(fname)
            return

        pathname = os.path.dirname(fname) + os.sep
        logfile, _ = QFileDialog.getOpenFileName(
            self, "Pick a log file", pathname,
            "Excel files (*.xlsx);;All Files (*.*)")
        if not logfile:
            return

        self.data = initialize_data()
        self.data['Settings']['FilePaths']['Pathname'] = pathname
        self._load_raw_data(pathname, logfile)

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

        common_all = np.intersect1d(np.intersect1d(depth_h, depth_f), depth_v)

        def filter_common(common, depths, amps, times, techs):
            mask = np.isin(depths, common)
            return depths[mask], amps[:, mask], times[:, mask], techs[mask]

        depth_h, amp_h, time_h, tech_h = filter_common(common_all, depth_h, amp_h, time_h, tech_h)
        depth_v, amp_v, time_v, tech_v = filter_common(common_all, depth_v, amp_v, time_v, tech_v)
        depth_f, amp_f, time_f, tech_f = filter_common(common_all, depth_f, amp_f, time_f, tech_f)
        common_depths = common_all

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
        n = len(self.data['Waveforms']['Horizontal']['Depth'] or [])
        self.statusBar().showMessage(f"Data loaded. {n} depth points.")

    # =========================================================================
    # Save
    # =========================================================================
    def on_save(self):
        default_path = self.data['Settings']['FilePaths'].get('Pathname', '')
        fname, _ = QFileDialog.getSaveFileName(
            self, "Save Data", default_path,
            "Pickle files (*.pkl);;All Files (*.*)")
        if fname:
            with open(fname, 'wb') as f:
                pickle.dump(self.data, f)
            self.statusBar().showMessage(f"Saved to {fname}")

    # =========================================================================
    # Plot Velocity (mirrors fcn_Plot_Velocity.m exactly)
    # =========================================================================
    def on_update(self):
        self.plot_velocity()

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

        # DTSM fast=cyan, slow=black — already ft/sec
        if self.vs_dtsm_check.isChecked():
            dtsm = self.data['Logs']['DTSM']['Values']
            if dtsm is not None and len(dtsm) > 0:
                ax.plot(dtsm[:, 1], dtsm[:, 0], 'c-', linewidth=0.8)
                legend.append('DTSMf')
                if dtsm.shape[1] >= 3:
                    ax.plot(dtsm[:, 2], dtsm[:, 0], 'k-', linewidth=0.8)
                    legend.append('DTSMs')

        # CoreLogger (black) — already ft/sec
        if self.vp_corelogger_check.isChecked():
            cl = self.data['Logs']['CoreLogger']['Values']
            if cl is not None and len(cl) > 0:
                ax.plot(cl[:, 1], cl[:, 0], 'k-', linewidth=0.8)
                legend.append('CoreLogger')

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
        self.vel_figure.tight_layout()
        self.vel_canvas.draw()

    # =========================================================================
    # Waveform Navigation (mirrors fcn_Plot_Waveform.m)
    # =========================================================================
    def on_next(self):
        self._navigate_waveform(1)

    def on_previous(self):
        self._navigate_waveform(-1)

    def _navigate_waveform(self, shift):
        """Navigate and plot waveforms.

        MATLAB behavior:
        - Finds closest depth from text box, then shifts +/-1
        - P marker = blue 'o', S marker = red 'o' on all waveforms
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

                ax.plot(t_us, amp, colr, linewidth=0.7)

                if arr is not None and dp < len(arr):
                    p_sec = arr[dp, 1]
                    s_sec = arr[dp, 2]

                    # Find sample indices matching arrival times (rounded)
                    t_sec = wf['Time'][:, dp]
                    p_idx = np.argmin(np.abs(np.round(t_sec, 8) - np.round(p_sec, 8)))
                    s_idx = np.argmin(np.abs(np.round(t_sec, 8) - np.round(s_sec, 8)))

                    if p_idx == 0:
                        p_idx = 0
                    if s_idx == 0:
                        s_idx = 0

                    # P = blue circle, S = red circle (matches MATLAB)
                    if p_sec > 0:
                        ax.plot(p_sec * 1e6, amp[p_idx], 'bo',
                                markersize=10, markerfacecolor='none', linewidth=1.5)
                    if s_sec > 0:
                        ax.plot(s_sec * 1e6, amp[s_idx], 'ro',
                                markersize=10, markerfacecolor='none', linewidth=1.5)

                    # ylim based on S-wave amplitude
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
            self.vel_figure.tight_layout()
            self.vel_canvas.draw()

        self.statusBar().showMessage(
            f"Depth: {current_depth:.2f} ft  |  Index: {dp + 1}/{n_depths}")

    # =========================================================================
    # Edit Picks (mirrors fcn_Edit_Picks_Simple.m)
    # =========================================================================
    def on_edit_picks(self):
        """Edit picks: click twice per waveform. Sorts: smaller=P, larger=S."""
        wf_h = self.data['Waveforms']['Horizontal']
        if wf_h['Depth'] is None or len(wf_h['Depth']) == 0:
            self.statusBar().showMessage("No data loaded.")
            return

        dp = self._get_depth_position()
        if dp is None:
            self.statusBar().showMessage("Enter a depth value first.")
            return

        self.statusBar().showMessage(
            "EDIT MODE: Click twice per waveform (picks sorted: earlier=P, later=S). "
            "Press Enter when done.")

        self._edit_depth_position = dp
        self._pick_clicks = {'Horizontal': [], 'FortyFiveDeg': [], 'Vertical': []}
        self._pick_cids = []

        for orient, canvas, ax in [
            ('Horizontal', self.wf_h_canvas, self.wf_h_ax),
            ('FortyFiveDeg', self.wf_45_canvas, self.wf_45_ax),
            ('Vertical', self.wf_v_canvas, self.wf_v_ax),
        ]:
            cid = canvas.mpl_connect('button_press_event',
                lambda ev, o=orient, a=ax, c=canvas: self._on_pick_click(ev, o, a, c))
            self._pick_cids.append((canvas, cid))
            cid = canvas.mpl_connect('key_press_event', self._on_pick_done)
            self._pick_cids.append((canvas, cid))

    def _on_pick_click(self, event, orient, ax, canvas):
        if event.inaxes != ax or event.xdata is None:
            return
        clicks = self._pick_clicks[orient]
        if len(clicks) >= 2:
            return

        clicks.append(event.xdata)
        colors = {'Horizontal': 'blue', 'FortyFiveDeg': 'red', 'Vertical': 'green'}
        ax.axvline(x=event.xdata, color=colors[orient], linestyle=':', alpha=0.6)
        canvas.draw()

        if len(clicks) == 2:
            # Sort: smaller = P, larger = S (matches MATLAB sort([Val1 Val2]))
            sorted_t = sorted(clicks)
            idx = self._edit_depth_position
            arr = self.data['Output']['ArrivalTime'][orient]['Values']
            if arr is not None and idx < len(arr):
                arr[idx, 1] = sorted_t[0] * 1e-6
                arr[idx, 2] = sorted_t[1] * 1e-6
            self.statusBar().showMessage(
                f"{orient}: P={sorted_t[0]:.2f} \u03bcs, S={sorted_t[1]:.2f} \u03bcs. "
                "Press Enter when all done.")

    def _on_pick_done(self, event):
        """Finish editing: recalculate ALL velocities (matches MATLAB)."""
        if event.key not in ('enter', 'return'):
            return

        for canvas, cid in self._pick_cids:
            canvas.mpl_disconnect(cid)
        self._pick_cids = []

        try:
            dl = float(self.vh_distance_text.text())
            dl45 = float(self.deg45_distance_text.text())
        except (ValueError, TypeError):
            dl = self.data['Settings']['Experiment']['Values'][0]
            dl45 = self.data['Settings']['Experiment']['Values'][1]

        self.data['Settings']['Experiment']['Values'] = [dl, dl45]
        self.data = recalc_all_velocities(self.data)

        self._navigate_waveform(0)
        self.statusBar().showMessage("Pick editing complete. All velocities recalculated.")

    # =========================================================================
    # Remove Points (mirrors fcn_Remove_P/S_Point.m — sets to -1)
    # =========================================================================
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

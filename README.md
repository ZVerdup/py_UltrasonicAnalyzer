# Ultrasonic Analyzer v4 — Python Port

Python recreation of the MATLAB GUIDE Ultrasonic Analyzer v4 application for analyzing ultrasonic waveform data from rock core samples.

## Features

- **Load raw data** from tab-delimited waveform files organized in subdirectories (vertical/45°/horizontal orientations)
- **Load saved sessions** from `.pkl` (Python) or `.mat` (MATLAB) files
- **Automatic or manual peak picking** for P-wave and S-wave arrivals
- **Velocity calculation** from arrival times and transducer spacing
- **Velocity vs depth plot** with overlay of log data (DTCO, DTSM, CoreLogger)
- **Waveform display** for all three orientations with arrival markers
- **Interactive pick editing** — click on waveforms to set P/S arrival times
- **Remove individual points** for any orientation/wave type
- **Keyboard shortcuts**: `N` = Next, `B` = Previous, `V` = Edit Picks

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python ultrasonic_analyzer_V1.py
```

### Loading Data

**From raw files:** Click **Load** → select any file in the data folder → then select the log Excel file. The app expects:
- A parent directory containing numbered subfolders
- Each subfolder has tab-delimited files where the 5th character of the filename indicates orientation:
  - `1` = Vertical
  - `2` = 45-degree  
  - `3` = Horizontal
- File format: depth at row 3/col 2, tech picks at rows 12-13/col 2, amplitude data from row 16 onward

**From saved session:** Click **Load** → select a `.pkl` or `.mat` file.

### Workflow

1. Load data
2. Use **Next/Previous** (or `N`/`B` keys) to navigate through depth points
3. Review waveforms and picks on the right-side plots
4. Use **Edit Picks** (or `V` key) to interactively re-pick arrivals:
   - Click once for P-wave pick, twice for S-wave pick
   - Press **Enter** when done
5. Use **Remove** buttons to discard bad velocity picks
6. Toggle log/velocity traces with checkboxes, click **Update** to refresh
7. **Save** your session as a `.pkl` file

### Settings

- **V & H Distance**: Transducer spacing for vertical and horizontal measurements (inches)
- **45deg Distance**: Transducer spacing for 45-degree measurements (inches)  
- **User Picks**: When checked, uses technician picks from the files; when unchecked, auto-picks peaks
- **Auto Ylim**: Automatically scale waveform y-axes
- **Xlim**: Maximum time to display on waveform plots (microseconds)

## File Format Notes

The MATLAB version used several external functions (`fcn_InitializeData`, `fcn_Plot_Velocity`, `fcn_Plot_Waveform`, `fcn_Edit_Picks_Simple`, `fcn_Remove_P_Point`, `fcn_Remove_S_Point`, `fcn_Data_Depth_Sort`, `sort_nat`). All of this functionality is integrated directly into the Python application.

## Todo
- Add plot tools to waves so you can zoom and pan the waveforms
- Add functionality to get back a cursor if its been deleted using a "Remove" button.
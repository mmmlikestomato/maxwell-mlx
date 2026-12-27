# Maxwell Studio 0.2.0rc1 user guide

[中文](studio_zh.md) · Internal preview candidate. Requires an Apple Silicon Mac, Metal, a desktop session and Python 3.11 or later. Tested on macOS 27.2 with Python 3.13. No signed standalone installer is included.

## Install and launch

Start in the unpacked source root with a fresh virtual environment.

```sh
python3 -m venv .studio-env
source .studio-env/bin/activate
python -m pip install ".[studio]"
python -m pip check
maxwell-studio
```

For the core alone use `python -m pip install .`. For a local wheel use `python -m pip install "./maxwell_mlx-0.2.0rc1-py3-none-any.whl[studio]"`. Reactivate the same environment for later sessions. Studio also starts with `python -m maxwell_mlx.studio`. It needs neither a development tmp folder nor a precompiled local dispatch library.

## First run

1. Pick Project → Templates. Weak guide models an 8.16 µm slab, Layered a 0.56 µm core, Straight waveguide uses a point source, Scattering provides three rods for sweeps and PEC cavity uses a pulse with reflecting walls.
2. Select Layered, keep Slab mode +x enabled and click Run Metal. Watch the field travel to the right. Pause and Resume control playback during computation. Stop ends the job. Scrub or Replay the recording, then use Export GIF.
3. Design enlarges the editor, Simulate combines fields with charts and Analyze shows all four charts. Light / Dark switches appearance. Zoom with the wheel, pan with the right button and reset with Fit. Scroll the Inspector for more settings.
4. Drag Box or Disk to draw. Drag objects with Select. Later shapes override earlier ones. Positions and dimensions use grid intervals, pitch and wavelength use µm, and n is the refractive index. Set PML cells to 0 for PEC. Check Preflight before running.
5. Click Probe to place P, then A and B for input and output sections. Choose Scattering and set Sweep endpoints and count. Run λ sweep compares each wavelength against air. R uses the air reference at A and T/air uses B. Their sum cannot determine absorption. Guided projects show section flux only. All presets approximate 2D TMz propagation.
6. Export data creates a result folder with the project, CSV, PNG and PDF. Time traces use the main wavelength. The sweep chart combines all wavelengths. The Ez display limit affects colors only.

## Saving and recovery

Use ⌘S to choose a .mxsim path, ⌘O to open and ⌘N for a new project. Projects hold geometry, sources, monitors and simulation settings. Export results before editing because edits clear replay. Committed changes create a separate per-window draft in Recovery under the user settings directory. Uncommitted text is excluded. Manual save or confirmed discard clears the current draft.

After an unexpected exit, relaunch and choose Yes to recover an unsaved project, Cancel to defer or Discard to remove the draft. Save the recovered copy and rerun. GPU state and replay are excluded. Studio retains damaged drafts and reports their location. If autosave fails, save manually and check permissions and space. Canceling a save during close keeps the window open.

## Troubleshooting

If PySide6 is missing, verify your environment and install the studio extra. Launch from a local desktop session with Metal access. Increase Frame stride if replay exceeds 128 MiB. Probes still sample every step. The previous v0.1.1 release lacks the desktop entry point.

## Development build · Parametric layers (GUI21–35)

Use the updated source checkout. The previous 0.2.0rc1 wheel predates this editor. Open Project → Parametric layers. Apply commits one undoable edit and triggers draft protection. Cancel drops pending changes. Save a separate copy because older applications cannot read v2 layer projects. Legacy v1 objects still use cells.

- Define parameters in order, e.g. `width=480nm`, `r=1.6um`, `lead=6.4-r`. Use parentheses and +, −, *, /. Bare lengths are µm. Numeric suffixes include nm, µm, um and mm. Conversion is numeric without dimensional checks. Angles are degrees. Changing pitch preserves layer dimensions. Adjust the domain, legacy objects, source and monitors separately.
- Box and Region use center, width, height and counterclockwise rotation. Region marks design nodes only. Disk uses Width as diameter. Arc uses centerline diameter, thickness, start angle from +x and signed sweep in Points. For Polygon enter local vertices such as `0,0;1,0;0,1` or enable Trace polygon, click three or more vertices and uncheck to close. Use simple contours.
- Select rows to group, copy, mirror about the vertical centerline or lock. Click the preview to move the first selected origin and translate the selection. Snap targets grid nodes. Scroll horizontally for Count, Step X/Y, Group, Points, Show and Lock. Show=0 excludes a layer from simulation. Locked rows still inherit changed parameters.
- Index accepts constant nondispersive presets or custom values. Layers run top to bottom over legacy objects. Union paints over earlier material, Cut restores air and Intersect retains earlier material inside the union of this row's instances. The preview uses solver nodes. Partial shapes clip to the grid. Empty instances block Apply. Limits are 128 rows and 256 instances.
- Open the [S bend](devlog/gui35_data/bend.mxsim), check the mesh and run Metal. Changing r shifts the input and output centerlines. Reposition monitors accordingly.

## Development build · Photonics GUI36–45

1. Open the [original bend](devlog/gui45_data/original.mxsim) in the updated checkout. Select Inspector → Modes & S parameters. A CPU process runs frequency sweeps. Run Metal in the main window runs time-domain propagation.
2. Select M (0 for the fundamental) and Solve modes to inspect both lead profiles at the project wavelength. Use lossless nondispersive 2D TMz guides along x. Keep the leads uniform through the PML and port pairs. Place the left source before A and its mirrored counterpart beyond B. Cutoff and unconfined modes are rejected.
3. Enter coordinates in µm and pitch in nm. Auto pitch estimates the spacing from the project wavelength, peak index and requested resolution, rounding down to nm. Only purely parametric projects support physical remeshing. Apply mode & grid snaps locations, PML depth and duration to the new grid and enables the selected Metal launch. The main Inspector pitch retains its cell-based behavior. Check convergence separately.
4. Set 1.50–1.60 µm and 5 samples. Use Scan only for one geometry. For this 12.8 × 8 µm example choose S bend ° and enter 75,60,50,45. This preset assumes endpoint heights of 2.4 and 5.6 µm. Alternatively choose a parameter name and enter up to 16 numeric candidates (lengths in µm). Run sweep uses two launches per wavelength, up to 31 wavelengths and 300,000 nodes. Close stops the process.
5. Curves compare the original with the best worst-case transmission. The table shows the selected complex S matrix referenced to A and B, output index first. Export CSV includes all candidates. Apply best commits the selected design. This same-order two-port analysis excludes other modes and radiation from T. See the [validation record](devlog/gui45.md).

## Development build · Energy and leakage

Open the [optimized bend](devlog/gui45_data/optimized.mxsim) and select Inspector → Energy & leakage. A separate steady-state solve uses left incidence in the chosen mode at the project wavelength. Uniform leads and lossless media are required. This analysis is independent of pulse settings and replay frames.

The upper maps show real Ez and cycle-averaged energy density. The lower left uses color for mean power magnitude and normalized arrows for direction. The two strips on the right measure signed outward flux at the upper and lower boundaries between the dashed planes. Red means outward, blue inward. A peak locates a crossing, not necessarily its origin. Each window scales independently. For comparisons use [matched scales](devlog/flow_data/comparison.png).

Side outflow sums both strips. End residual includes nonmodal end flux and projection error. Closure is the signed four-face sum divided by incident modal power. Export data creates a new folder for balance.json, fields.npz, side.csv and energy.png. See the [validation record](devlog/flow.md).

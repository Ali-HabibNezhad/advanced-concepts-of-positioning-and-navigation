# Advanced Concepts of Positioning and Navigation

This repository contains Python implementations of several Global Navigation Satellite System (GNSS) positioning and estimation exercises. The project covers single point positioning, precise point positioning, relative positioning using double differences, ambiguity resolution, integrity monitoring, and stochastic analysis of GNSS observations.

The repository was developed as part of coursework in advanced positioning and navigation. The implementations focus on understanding the underlying mathematical models and estimation procedures rather than providing a production-ready GNSS processing library.

## Project Structure

```text
Advanced-concepts-of-positioning-and-navigation/
│
├── ambiguity-resolution-integrity/
│   └── ambiguity_resolution_integrity.py
│
├── double-differences-relative-positioning/
│   └── double_differences_relative_positioning.py
│
├── precise-and-single-point-positioning/
│   ├── precise_point_positioning.py
│   └── single_point_positioning.py
│
├── requirements.txt
└── README.md
```

The exact capitalization of the folders may differ from the structure above, depending on how the repository was created locally.

## Repository Content

### 1. Single Point Positioning

The single point positioning implementation estimates a receiver position from GNSS pseudorange observations using an iterative least-squares adjustment.

The script includes:

- Loading satellite position and observation data from MATLAB files
- Satellite skyplot generation
- Iterative estimation of receiver ECEF coordinates
- Receiver clock-error estimation
- Tropospheric correction using a Hopfield-type model
- Ionospheric correction using the Klobuchar model
- Satellite clock and relativistic corrections
- Conversion between ECEF and geodetic coordinates
- Calculation of GDOP, PDOP, TDOP, HDOP, and VDOP
- Transformation of covariance information from ECEF to a local topocentric system
- Accuracy analysis using a known reference position
- Visualization of North, East, and Up position errors

The estimation model follows the general pseudorange observation equation:

```text
P = rho + c * dt_receiver - c * dt_satellite + T + I + other corrections
```

where:

- `P` is the observed pseudorange
- `rho` is the geometric satellite-to-receiver distance
- `c` is the speed of light
- `dt_receiver` is the receiver clock error
- `dt_satellite` is the satellite clock error
- `T` is the tropospheric delay
- `I` is the ionospheric delay

The unknown receiver coordinates and receiver clock error are estimated iteratively until the coordinate correction falls below a selected convergence threshold.

### 2. Precise Point Positioning

The precise point positioning implementation processes code and carrier-phase observations for both static and kinematic positioning.

The script includes:

- Reading MATLAB v7.3/HDF5 GNSS datasets
- Selecting a four-hour observation interval
- Detection of visible satellites
- Assignment of one carrier-phase ambiguity per visible satellite
- Construction of epoch-wise design and weight matrices
- Elevation-dependent observation weighting
- Static PPP using a full one-step batch solution
- Static PPP using pre-elimination and back-substitution
- Kinematic PPP using pre-elimination and back-substitution
- Kinematic PPP using a full batch solution
- Receiver clock-error estimation
- Tropospheric zenith path delay estimation
- Carrier-phase ambiguity estimation
- Satellite visibility analysis
- DOP analysis
- Transformation of ECEF positions into a local North-East-Up frame
- Position time-series analysis
- Formal standard-deviation analysis
- Observation residual analysis for code and carrier phase
- Comparison of static and kinematic solutions

The parameter vector contains different groups of unknowns depending on the processing mode.

For the static solution, the global parameters include:

- Three receiver-coordinate corrections
- Tropospheric zenith path delay parameters
- Carrier-phase ambiguities

A separate receiver clock parameter is estimated for every epoch.

For the kinematic solution, the global parameters include:

- Tropospheric parameters
- Carrier-phase ambiguities

The epoch-specific parameters include:

- Three receiver-coordinate corrections
- One receiver clock parameter

The implementation demonstrates how nuisance parameters, such as epoch-specific receiver clock errors, can be eliminated from the normal equations and recovered later through back-substitution.

### 3. Double Differences and Relative Positioning

The relative-positioning implementation processes carrier-phase observations from two GNSS stations using single and double differences.

The script includes:

- Loading observation, satellite-position, elevation, signal-strength, and metadata information
- Automatic selection of the GNSS signal based on a configured identifier
- Mapping observation types to their corresponding wavelengths
- Elevation cutoff at 10 degrees
- Satellite visibility analysis
- Reference-satellite selection
- Generation of between-receiver single differences
- Generation of between-satellite double differences
- Triple-difference calculation
- Cycle-slip detection using a wavelength-dependent threshold
- Cycle-slip correction
- Integer ambiguity estimation
- Final double-difference residual calculation
- Residual analysis as a function of time and elevation
- Short-segment linear detrending
- Analysis of carrier-to-noise-density ratio, C/N0
- Estimation of a C/N0-dependent stochastic model

The double difference is formed from observations at two receivers and two satellites. It reduces or removes several common error terms, including receiver and satellite clock errors.

The implementation uses triple differences to identify discontinuities in the double-difference time series. A cycle slip is detected when the time difference exceeds a selected fraction of the carrier wavelength.

The script also estimates a noise model of the form:

```text
sigma = a * 10^(-(C/N0 - 45) / 20)
```

where:

- `sigma` is the estimated standard deviation of the detrended double-difference residual
- `a` is an estimated scale parameter
- `C/N0` is the carrier-to-noise-density ratio in dB-Hz

### 4. Ambiguity Resolution and Integrity

The ambiguity-resolution and integrity implementation studies linear combinations of GNSS observations, integer ambiguity candidates, and statistical acceptance regions.

The script includes:

- Loading multi-frequency code and carrier-phase observations
- Automatic detection of whether carrier-phase observations are stored in cycles or metres
- Melbourne-Wübbena linear combination
- Analysis of ionospheric amplification for different integer linear combinations
- Analysis of effective combined wavelengths
- Search over integer coefficient pairs
- Construction of a two-dimensional ambiguity confidence ellipse
- Enumeration of integer candidates within the ellipse
- Construction of a rectangular search region
- Integer ambiguity fixing by rounding
- Conditional position correction after ambiguity fixing
- Covariance update after ambiguity fixing
- Evaluation of ambiguity candidates using a quadratic selection criterion
- Best and second-best candidate identification
- Ratio-test calculation
- Visualization of the ambiguity search space and candidates

The Melbourne-Wübbena combination is useful because it combines code and carrier-phase observations in a way that supports wide-lane ambiguity analysis.

The ambiguity candidate quality is evaluated using a quadratic form:

```text
Omega = (N - N_hat)^T * Q_NN^(-1) * (N - N_hat)
```

where:

- `N_hat` is the float ambiguity estimate
- `N` is an integer ambiguity candidate
- `Q_NN` is the ambiguity covariance matrix
- `Omega` is the candidate-selection criterion

The ratio between the second-best and best candidate criteria can be used as an ambiguity-validation indicator.

## Main Topics Covered

This repository demonstrates the following concepts:

- GNSS observation modelling
- Least-squares estimation
- Static and kinematic positioning
- Single point positioning
- Precise point positioning
- Carrier-phase ambiguity estimation
- Integer ambiguity resolution
- Melbourne-Wübbena combinations
- Single, double, and triple differences
- Cycle-slip detection and correction
- Elevation-dependent weighting
- Tropospheric and ionospheric modelling
- Dilution of precision
- Covariance propagation
- Local North-East-Up transformations
- Pre-elimination and back-substitution
- Residual analysis
- C/N0-dependent stochastic modelling
- Integrity and statistical search regions

## Requirements

The scripts were developed in Python and use the following packages:

```text
numpy
scipy
matplotlib
h5py
```

Some scripts may import additional standard-library modules such as:

```text
os
re
```

A suitable `requirements.txt` file can contain:

```text
numpy
scipy
matplotlib
h5py
```

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Input Data

The scripts require MATLAB `.mat` files provided separately for the corresponding exercises.

Typical input files include datasets containing:

- GNSS code observations
- GNSS carrier-phase observations
- Satellite coordinates
- Elevation and azimuth angles
- Observation metadata
- Carrier-to-noise-density ratios
- Tropospheric mapping functions
- Receiver timestamps

The original datasets are not included in this repository unless explicit permission has been granted for redistribution.

Users must obtain the required datasets separately and place them in an appropriate local data directory.

A recommended structure is:

```text
Advanced-concepts-of-positioning-and-navigation/
│
├── data/
│   ├── single-point-positioning/
│   ├── precise-point-positioning/
│   ├── double-differences/
│   └── ambiguity-resolution/
```

## Configuring Data Paths

The original scripts may contain absolute Windows paths, for example:

```python
data_file = r"D:\course\exercise\data.mat"
```

These paths are specific to the original development computer and must be changed before running the scripts.

A portable alternative is:

```python
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
data_file = project_root / "data" / "exercise_folder" / "data.mat"
```

Each script should be updated so that the filename matches the actual dataset location.

## Running the Scripts

Run a script from the repository root or from its own folder.

Example:

```bash
python precise-and-single-point-positioning/single_point_positioning.py
```

```bash
python precise-and-single-point-positioning/precise_point_positioning.py
```

```bash
python double-differences-relative-positioning/double_differences_relative_positioning.py
```

```bash
python ambiguity-resolution-integrity/ambiguity_resolution_integrity.py
```

The scripts generate numerical results in the terminal and display plots using Matplotlib.

## Expected Outputs

Depending on the selected script, the outputs may include:

- Estimated ECEF receiver coordinates
- Estimated North-East-Up coordinate differences
- Receiver clock errors
- Tropospheric zenith path delays
- Carrier-phase ambiguity estimates
- Satellite visibility plots
- Skyplots
- DOP time series
- Static and kinematic position comparisons
- Formal standard deviations
- Code and phase residual plots
- Double-difference residual plots
- Cycle-slip detection plots
- C/N0-dependent noise-model plots
- Melbourne-Wübbena time series
- Ambiguity confidence ellipses
- Integer ambiguity candidate plots
- Ratio-test values

Exact numerical results depend on the input datasets, selected observation interval, reference satellite, signal type, and processing settings.

## Important Configuration Parameters

Several parameters are configured directly inside the scripts and may need to be adjusted.

Examples include:

```python
my_epoch = 939
```

```python
elev_cut_deg = 10.0
```

```python
duration_hours = 4
```

```python
sample_rate = 30
```

```python
matric_no = 10075939
```

```python
chi2_val = chi2.ppf(0.99, df=2)
```

Before publishing the repository, personal identifiers such as matriculation numbers should be replaced with generic configuration values where possible.

For example:

```python
signal_selection_id = 9
```

instead of:

```python
matric_no = 10075939
```

## Current Limitations

The current implementations have several limitations:

- The scripts depend on specific MATLAB dataset structures.
- Several processing parameters are hard-coded.
- Some scripts use absolute local file paths.
- The code is organized as exercise scripts rather than reusable Python modules.
- Plot generation is embedded directly in the processing workflow.
- Error handling is limited when expected MATLAB variables are missing.
- Reference-satellite selection may require manual adjustment.
- The ambiguity-fixing and ratio-test implementations are educational and should not be treated as operational integrity-monitoring software.
- The atmospheric models are simplified and are intended for coursework.
- The code has not been validated for real-time or safety-critical navigation applications.

## Recommended Future Improvements

Possible improvements include:

- Moving all settings into configuration files
- Adding command-line arguments
- Replacing absolute paths with relative paths
- Separating data loading, estimation, and plotting into modules
- Adding reusable GNSS utility functions
- Adding automated tests
- Adding logging instead of print statements
- Saving plots automatically
- Adding sample datasets or synthetic test data
- Adding result tables from the exercise reports
- Adding Jupyter notebooks for step-by-step demonstrations
- Adding a consistent naming convention across all scripts
- Adding type hints and docstrings
- Adding a license after confirming the right to publish the code

## Reproducibility

To reproduce the results:

1. Clone or download this repository.
2. Create a Python virtual environment.
3. Install the dependencies.
4. Obtain the required MATLAB datasets.
5. Place the datasets in the expected data directories.
6. Update the data paths in the scripts.
7. Check the configured epoch, signal, and reference-satellite settings.
8. Run the relevant Python script.

Example environment setup on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Example environment setup on Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Academic Use

This repository contains coursework implementations. Anyone using the code for study should understand the algorithms and comply with the academic-integrity rules of their institution.

The code should not be submitted as original work by another student.

## Data and Privacy

The repository should not contain:

- University login information
- Personal addresses
- API keys or passwords
- Private datasets
- Restricted course material
- Absolute local paths containing unnecessary personal information
- Student identification numbers unless intentionally retained

Before making the repository public, review every file and confirm that publication of the code and associated material is permitted.

## Author

Ali Habib Nezhad

## License

No license has currently been assigned.

Without an explicit license, the source code remains protected by copyright and may not automatically be reused, modified, or redistributed by others.

A license should only be added after confirming that the code and associated course material can be published and licensed.

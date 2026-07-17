#----------------------------------------- ALI HABIB NEZHAD-------------------------------------------#
# ----------------------Exercise 2: Double Differences and Relative Positioning ----------------------#
#--------------------------------------Date: 8. Dec 2025----------------------------------------------#
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
import re
from scipy.optimize import curve_fit
#=========================================================
# STEP 0: Load ACPN_DD.mat and understand the data structure
#=========================================================
# Load the MAT file
datafile = r"D:\1- COURSE\1- Second WISE2025\2- Advanced Concepts for Positioning and Navigation (Schön)\LAB\Exercise_2_Double_Differences_and_Relative_Positioning\ACPN_DD.mat"
mat = loadmat(datafile, squeeze_me=True, struct_as_record=False)
# print("Keys in MAT file:")
# print(mat.keys())
SATPOS   = mat["SATPOS"]
OMC      = mat["OMC"]
metadata = mat["metadata"]
# Extract OMC arrays
OMC_1 = OMC[0].OMC
OMC_2 = OMC[1].OMC

CN0_1 = OMC[0].CN0
CN0_2 = OMC[1].CN0
ELEV_1 = SATPOS[0].ELEV
ELEV_2 = SATPOS[1].ELEV
t1 = OMC[0].RxTime
t2 = OMC[1].RxTime
# nEpoch, nSat, nSignals = OMC_1.shape
# print(f"nEpoch={nEpoch}, nSat={nSat}, nSignals={nSignals}")
##########################################################

#                PLEASE CHOOSE YOUR SIGNAL

#####################################################
# Put YOUR matriculation number here:
matric_no = 10075939   # <-- EXAMPLE: ends with 9
# col_ref   = 32         # 33 
# col_other = 26         # 27
 #---------------------------------change it manually-----------------   
# For verifying with PDF 
# --------If you want to verify my code wth PDF value First Comment LINE 392 and 393 and then UNCONNENT below search: col_other  = int(idx_sorted[0])-----------
# col_ref   = 9         # 10
# col_other = 7        # 8
########################################################
# Observation type lists from metadata
obs_types_omc = list(metadata.obstype_omc)   # e.g. ['GL1C', 'GL2W', ..., 'CL6I', ...]
obs_types_cn0 = list(metadata.obstype_cn0)

# print("OMC observation types:", obs_types_omc)
# print("CN0 observation types:", obs_types_cn0)

def signal_from_matric_1_to_10(matric_no, obs_types):
    last_digit = int(str(matric_no)[-1])

    if last_digit == 0:
        last_digit = 10  
    if last_digit > len(obs_types):
        raise ValueError(
            f"Your signal index {last_digit} exceeds available signals "
            f"(only {len(obs_types)} signals in metadata.obstype_omc)."
        )
    idx = last_digit - 1
    return obs_types[idx], idx

suggested_signal, suggested_index = signal_from_matric_1_to_10(matric_no, obs_types_omc)
print(f"Suggested signal from matric number {matric_no}: {suggested_signal} (index {suggested_index})")
mySignal = suggested_signal

print("\nChosen signal:", mySignal)

# ---------------------------------------------------------
# OMC SIGNAL INDEX
# ---------------------------------------------------------
omc_types = list(metadata.obstype_omc)
# print("OMC observation types:", omc_types)

if mySignal not in omc_types:
    raise ValueError(f"{mySignal} not found in metadata.obstype_omc")

sigIndex = omc_types.index(mySignal)
# print("OMC index (sigIndex):", sigIndex)

# ---------------------------------------------------------
# CN0 SIGNAL INDEX (robust matching because OMC and CN0 names differ)
# ---------------------------------------------------------
cn0_types = list(metadata.obstype_cn0)
# print("CN0 observation types:", cn0_types)

# First try exact match
if mySignal in cn0_types:
    cn0Index = cn0_types.index(mySignal)
    print("Exact CN0 match found:", mySignal)

else:
    # Build name candidates
    candidates = []
    # Replace first 'L' with 'S'  → GL1C → GS1C, CL2I → CS2I
    if "L" in mySignal:
        candidates.append(mySignal.replace("L", "S", 1))
    # Replace second letter with S → GL1C → GS1C
    if len(mySignal) >= 2:
        candidates.append(mySignal[0] + "S" + mySignal[2:])
    #  Drop last character (GL1C → GL1)
    candidates.append(mySignal[:-1])
    #  Drop both modulation chars → GL1C → G1
    if len(mySignal) >= 3:
        candidates.append(mySignal[0] + mySignal[2])

    print("Trying CN0 alternative names:", candidates)

    found = False
    for c in candidates:
        if c in cn0_types:
            cn0Index = cn0_types.index(c)
            print(f"Mapped CN0 signal: {mySignal} → {c}")
            found = True
            break

    if not found:
        print("\nWARNING: CN0 match for", mySignal, "NOT FOUND.")
        print("CN0 signals available:", cn0_types)
        print("Falling back to cn0Index = sigIndex (may be incorrect).")
        cn0Index = sigIndex

print("Final CN0 index (cn0Index):", cn0Index)
# ---------------------------------------------------------
# WAVELENGTH
# ---------------------------------------------------------
lambda_map = {
    "GL1C": metadata.lambdaG1,
    "GL2W": metadata.lambdaG2,
    "GL5Q": metadata.lambdaG5,

    "EL1C": metadata.lambdaE1,
    "EL5Q": metadata.lambdaE5,
    "EL7Q": metadata.lambdaE7,
    "EL8Q": metadata.lambdaE8,

    "CL2I": metadata.lambdaC2,
    "CL6I": metadata.lambdaC6,
    "CL7I": metadata.lambdaC7,
}

if mySignal not in lambda_map:
    raise ValueError(f"No wavelength defined for {mySignal}")

lambda_val = lambda_map[mySignal]
print("Using wavelength λ =", lambda_val, "m")
#=========================================================
#            STEP 1: Elevation cut-off (10°) 
#=========================================================
#  Elevation cut-off
elev_cut_deg = 10.0
elev_cut_rad = np.deg2rad(elev_cut_deg)
print(f"Elevation cut-off: {elev_cut_deg}° = {elev_cut_rad:.4f} rad")

# GNSS system from signal, e.g. "GL1C" -> "G" -> find index in metadata.GNSS
gnss_letter = mySignal[0]                     # 'G', 'E' or 'C'
gnss_list = list(metadata.GNSS)               # e.g. ['G', 'E', 'C']
gnss_index = gnss_list.index(gnss_letter)

# ORIGINAL elevation for this GNSS 
elev1_orig = ELEV_1[:, :, gnss_index]         # station 1
elev2_orig = ELEV_2[:, :, gnss_index]         # station 2 (SEP1)

# Build masks: 
mask1_low = elev1_orig < elev_cut_rad         # [nEpoch x nSat]
mask2_low = elev2_orig < elev_cut_rad

print(f"Station 1: {mask1_low.sum()} obs < {elev_cut_deg}°")
print(f"Station 2: {mask2_low.sum()} obs < {elev_cut_deg}°")

OMC_1_cut = OMC_1.copy()
OMC_2_cut = OMC_2.copy()
CN0_1_cut = CN0_1.copy()
CN0_2_cut = CN0_2.copy()

elev1_cut = elev1_orig.copy()
elev2_cut = elev2_orig.copy()

# Apply NaN cut to copies only
elev1_cut[mask1_low] = np.nan
elev2_cut[mask2_low] = np.nan

# Apply same cut to OMC and CN0 for YOUR signal only (sigIndex)
OMC_1_cut[mask1_low, sigIndex] = np.nan
OMC_2_cut[mask2_low, sigIndex] = np.nan

# Apply same cut to CN0 for YOUR signal only (cn0Index)
CN0_1_cut[mask1_low, cn0Index] = np.nan    # CHANGED
CN0_2_cut[mask2_low, cn0Index] = np.nan 

print(f"Applied elevation mask to OMC (sigIndex={sigIndex}) "
      f"and CN0 (cn0Index={cn0Index}) for {mySignal}")
#---------------------------------------------------------
#               Elevation  vs Time Plot
#---------------------------------------------------------
time_hours = t2 / 3600.0                      # SEP1 time in hours
nEpoch, nSat = elev2_orig.shape

# Try to get real satellite IDs; if not available, use 1..nSat
sat_struct = SATPOS[1]
field_candidates = ["SATID", "PRN", "SVID", "sv", "id"]
sat_ids = None
# we actually dont have satellite ID
sat_ids = np.arange(1, nSat + 1)
print("No PRN field found in SATPOS[1]; using 1..nSat as labels.")

valid_mask = (np.isfinite(elev2_orig) & (elev2_orig > 0)).any(axis=1)
t_valid = time_hours[valid_mask]
t_min = t_valid.min()
t_max = t_valid.max()

plt.figure(figsize=(12, 6))
for j in range(nSat):
    elev_deg_full = np.rad2deg(elev2_orig[:, j])
    if np.isfinite(elev_deg_full).any():
        prn = int(sat_ids[j])
        label = f"{gnss_letter}{prn:02d}"
        plt.plot(time_hours, elev_deg_full, linewidth=2.5, label=label)

# --- Cutoff angle line ---
elev_ct= 10
cut_line = plt.axhline(y=elev_ct,color="k",linestyle="--",linewidth=3.5)
cut_line.set_label(f"Cutoff angle = {elev_ct}°")  
plt.xlabel("Time [hours]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel("Elevation [deg]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.grid(True)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.xlim(t_min, t_max)
plt.legend(loc="center left",bbox_to_anchor=(1.02, 0.5),fontsize=9)
plt.tight_layout()
plt.show()
#=========================================================
#        STEP 2 plot of Carrier-phase visibility
#=========================================================
# Extract visibility for your signal at SEP1
L_sep1 = OMC_2_cut[:, :, sigIndex]      # shape [nEpoch x nSat]
nEpoch, nSat = L_sep1.shape
time_hours = t2 / 3600.0
# Visibility strictly from OMC (NOT elevation)
vis = np.isfinite(L_sep1)
print(f"Visibility matrix shape: {vis.shape}")
print(f"Valid OMC observations: {vis.sum()}")
prn_values = np.arange(1, nSat + 1)

plt.figure(figsize=(12, 6))
for j in range(nSat):
    idx = np.where(vis[:, j])[0]
    if idx.size == 0:
        continue
    prn_label = prn_values[j]         
    t_block_groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)

    for block in t_block_groups:
        if block.size == 0:
            continue
        t_block = time_hours[block]

        plt.plot(t_block,prn_label * np.ones_like(t_block),color='blue',linewidth=2.5,solid_capstyle='round')
plt.xlabel("GPS Time [hours]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel("PRN", fontsize=12, fontweight='bold', fontstyle='italic')
# plt.title(f"Station SEP1 — {mySignal} Availability", 
#           fontsize=14, fontweight='bold', fontstyle='italic')
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)
t_min = np.nanmin(time_hours[np.isfinite(vis).any(axis=1)])
t_max = np.nanmax(time_hours[np.isfinite(vis).any(axis=1)])
plt.xlim(t_min, t_max)
plt.tight_layout()
plt.show()

#=========================================================
#               STEP 3 Double Difference
#=========================================================
def genDD(OMC_STA1, OMC_STA2, refSatId):
    # single differences (station differencing)
    SD = OMC_STA1 - OMC_STA2
    # double differences (satellite differencing)
    SD_ref = SD[:, refSatId].reshape(-1, 1)
    DD = SD - SD_ref
    # ref satellite column is zero; you can set to NaN if desired
    DD[:, refSatId] = np.nan
    return DD

def checkCycleSlip(DD, lambda_val):
    DD_chk = DD.copy()
    nEpoch, nSat = DD_chk.shape
    # Triple differences (time differences)
    TD = np.diff(DD_chk, axis=0)          # [nEpoch-1 x nSat]
    # Threshold λ/4
    threshold = 0.25 * lambda_val
    slip_mask = np.abs(TD) > threshold    # True where slip detected
    # Repair: for each slip, shift all following epochs
    for j in range(nSat):
        slip_epochs = np.where(slip_mask[:, j])[0]  # indices in TD

        for k in slip_epochs:
            # jump between epoch k and k+1
            jump = DD_chk[k+1, j] - DD_chk[k, j]

            # how many cycles?
            N_jump = np.round(jump / lambda_val)     # integer cycles

            # remove that jump from all following epochs
            correction = N_jump * lambda_val         # back to meters
            DD_chk[k+1:, j] -= correction

    return DD_chk

def genDDamb(DD_chk, lambda_val):

    nEpoch, nSat = DD_chk.shape
    DD_amb = np.full_like(DD_chk, np.nan)

    for j in range(nSat):
        col = DD_chk[:, j]
        valid = np.isfinite(col)

        if valid.sum() == 0:
            continue
        # mean DD for that sat
        DD_mean = np.nanmean(col[valid])
        # ambiguity in cycles (integer)
        N_hat = np.round(DD_mean / lambda_val)
        # convert back to meters
        amb_m = N_hat * lambda_val
        # fill entire column with ambiguity value
        DD_amb[:, j] = amb_m

    return DD_amb
#---------------           main                 ------------

# OMC for your signal at both stations
L1 = OMC_1_cut[:, :, sigIndex]   # EE01
L2 = OMC_2_cut[:, :, sigIndex]   # SEP1

#-----------------------------------------------------------------------
# L_sep1: OMC at SEP1 for your signal (after elevation cutoff!), shape [nEpoch, nSat]
L_sep1 = OMC_2_cut[:, :, sigIndex]
nEpoch, nSat = L_sep1.shape

# Raw elevation for correct GNSS and station SEP1
gnss_letter = mySignal[0]               # 'G', 'E', or 'C'
gnss_list   = list(metadata.GNSS)
gnss_index  = gnss_list.index(gnss_letter)

ELEV_2_raw  = SATPOS[1].ELEV           # [nEpoch, nSat, nGNSS]
elev2_raw   = ELEV_2_raw[:, :, gnss_index]      # [nEpoch, nSat]
elev2_deg   = np.rad2deg(elev2_raw)

# Visibility counts (for your signal)
visible_counts = np.isfinite(L_sep1).sum(axis=0)      # [nSat]

# Mean elevation where OMC exists (only when visible)
mean_elev_deg = np.full(nSat, np.nan)
for j in range(nSat):
    vis_j = np.isfinite(L_sep1[:, j])
    if vis_j.any():
        mean_elev_deg[j] = np.nanmean(elev2_deg[vis_j, j])

# Selection criteria
min_epochs   = int(0.3 * nEpoch)   # e.g. visible at least 30% of time
min_mean_elev = 40.0               # degrees

candidate_mask = (
    (visible_counts >= min_epochs) &
    np.isfinite(mean_elev_deg) &
    (mean_elev_deg >= min_mean_elev)
)

candidates = np.where(candidate_mask)[0]

if candidates.size < 2:
    print("Warning: fewer than 2 satellites fulfill criteria; falling back to old method.")
    # fallback: original logic
    col_ref = int(np.argmax(visible_counts))
    visible_counts_tmp = visible_counts.copy().astype(float)
    visible_counts_tmp[col_ref] = -1
    col_other = int(np.argmax(visible_counts_tmp))
else:
    # Sort candidates by visibility (descending)
    idx_sorted = candidates[np.argsort(-visible_counts[candidates])]

#----------------------Mannuallll change hereee-------------
    # For manual value COMMENT these 2 LINE
    col_other  = int(idx_sorted[0])
    col_ref = int(idx_sorted[1])

# -------------------------------------------------------------------

print("------------------------------------------------")
print("Reference satellite (auto-selected):")
print(f"  col index     : {col_ref}, PRN={col_ref+1} ")
print(f"  mean elev [°] : {mean_elev_deg[col_ref]:.1f}")
print(f"  epochs vis    : {visible_counts[col_ref]}")

print("Other satellite (auto-selected):")
print(f"  col index     : {col_other}, PRN={col_other+1}")
print(f"  mean elev [°] : {mean_elev_deg[col_other]:.1f}")
print(f"  epochs vis    : {visible_counts[col_other]}")
print("------------------------------------------------")
# RAW DD (Task 2)
DD = genDD(L1, L2, col_ref)    # full DD matrix [nEpoch × nSat]
DD_raw = DD[:, col_other]      # the satellite you want to plot
# Cycle-slip correction (Task 3a)
DD_chk = checkCycleSlip(DD, lambda_val)
#Ambiguity determination (Task 3b)
DD_amb = genDDamb(DD_chk, lambda_val)
# Final DD
DD_final = DD_chk - DD_amb
DD_final_pair = DD_final[:, col_other]

#=========================================================
# plot – Cycle slip in DD residuals (raw DD + markers)
#=========================================================
# Triple differences to detect slips
TD_pair = np.diff(DD_raw)
time_td = time_hours[1:]

threshold = 0.25 * lambda_val
slip_mask = np.abs(TD_pair) > threshold
slip_times = time_td[slip_mask]
slip_vals  = DD_raw[1:][slip_mask]
plt.figure(figsize=(10, 5))
# Raw DD residual
plt.plot(time_hours, DD_raw, color="blue", linewidth=1.3, label=r"DD$_{raw}$")
plt.plot(slip_times, slip_vals, "rx", markersize=8, label="Detected cycle slip")
plt.xlabel("GPS Time [hours]", fontsize=12,  fontweight='bold', fontstyle='italic')
plt.ylabel(r"$\mathbf{DD}_{\mathbf{raw}}$ (" + mySignal + ") [m]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')

plt.legend(fontsize=10, loc="best")
plt.tight_layout()
plt.show()

# =========================================================
# plot - Triple differences of DD residuals
# =========================================================
plt.figure(figsize=(10, 5))
# Triple differences line
plt.plot(time_td,TD_pair,  color="blue",linewidth=1.5,label=fr"{gnss_letter}{col_other+1:02d}, ref {gnss_letter}{col_ref+1:02d}")
# plt.title(r"Triple Differences of $\mathbf{DD}$ Residuals (Baseline EE01–SEP1)",fontsize=14,fontweight='bold',fontstyle='italic')
plt.xlabel( "GPS Time [hours]",fontsize=12,fontweight='bold',fontstyle='italic')
plt.ylabel(rf"$\mathbf{{TD}}\;({mySignal})$ [m]", fontsize=12, fontweight='bold',fontstyle='italic')

plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.legend(fontsize=10, loc="best")
plt.tight_layout()
plt.show()
# #=========================================================
# # Plot - DD residuals after cycle slip correction
# #=========================================================

DD_chk_pair = DD_chk[:, col_other]   # after slip correction but before ambiguity
plt.figure(figsize=(10, 5))
# Plot the DD_chk residuals
plt.plot(time_hours, DD_chk_pair, color="blue", linewidth=1.2, label=fr"{gnss_letter}{col_other+1:02d} - {gnss_letter}{col_ref+1:02d}")
# plt.title(  r"DD Residuals After Cycle Slip Correction", fontsize=14, fontweight='bold', fontstyle='italic')
plt.xlabel( "GPS Time [hours]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel( rf"$\mathbf{{DD}}_{{\mathbf{{check}}}}$ ({mySignal}) [m]",  fontsize=12,  fontweight='bold',  fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)

plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.legend(fontsize=10, loc="best")
plt.tight_layout()
#---------------------------------
valid = np.isfinite(DD_chk_pair)
xmin = time_hours[valid].min()
xmax = time_hours[valid].max()
plt.xlim(xmin, xmax)
plt.show()

# #=========================================================
# # Plot – Final DD residuals against time
# #=========================================================
plt.figure(figsize=(10, 5))
plt.plot( time_hours, DD_final_pair,color="blue",linewidth=1.2,
    label=fr"{gnss_letter}{col_other+1:02d} wrt {gnss_letter}{col_ref+1:02d}")
# plt.title( r"Final $\mathbf{DD}_{\mathbf{final}}$ Residuals Against Time",fontsize=14,fontweight='bold',fontstyle='italic')
plt.xlabel("GPS Time [hours]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel(rf"$\mathbf{{DD}}_{{\mathbf{{final}}}}$ ({mySignal}) [m]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)

plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.legend(fontsize=10, loc="best")
plt.tight_layout()
valid = np.isfinite(DD_chk_pair)
xmin = time_hours[valid].min()
xmax = time_hours[valid].max()
plt.xlim(xmin, xmax)
plt.show()

# ============================================
# Step 4 – Combined Plot (Time + Elevation)
# ============================================

# Elevation in degrees at SEP1 for the selected satellite
elev_deg = np.rad2deg(elev2_orig[:, col_other])
# Valid points
valid = np.isfinite(DD_final_pair) & np.isfinite(elev_deg)
t_all    = time_hours[valid]
dd_all   = DD_final_pair[valid]
elev_all = elev_deg[valid]
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot( t_all, dd_all,color='blue', linewidth=1.2)
plt.xlabel("GPS Time [hours]",fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel( rf"$\mathbf{{DD}}_{{\mathbf{{final}}}}$ ({mySignal}) [m]",fontsize=12, fontweight='bold', fontstyle='italic')
# plt.title(r"Final $\mathbf{DD}_{\mathbf{final}}$ Residual vs Time",fontsize=14, fontweight='bold', fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
# #---------------------------------
valid = np.isfinite(DD_chk_pair)
xmin = time_hours[valid].min()
xmax = time_hours[valid].max()
plt.xlim(xmin, xmax)
plt.legend(fontsize=10, loc="best")
# --------------------------------------------------------
# (2) DD_final vs ELEVATION (full session)
# --------------------------------------------------------
plt.subplot(1, 2, 2)
# One-line scatter as you screamed for:
plt.scatter(elev_all, dd_all, s=3, color='blue')
# plt.plot( t_all, dd_all,color='blue', linewidth=1.2, label=fr"{gnss_letter}{col_other+1:02d} wrt {gnss_letter}{col_ref+1:02d}")
plt.xlabel("Elevation [deg]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel( rf"$\mathbf{{DD}}_{{\mathbf{{final}}}}$ ({mySignal}) [m]",fontsize=12, fontweight='bold', fontstyle='italic')
# plt.title(r"Final $\mathbf{DD}_{\mathbf{final}}$ Residual vs Elevation", fontsize=14, fontweight='bold', fontstyle='italic')

plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.tight_layout()
plt.show()


####################################################################

#          Second Part:Stochastics of GNSS Observations

####################################################################

# ============================================
# GLOBAL Step 1 -120 s linear detrending
# for ALL satellites over FULL time
# Result: DD_pure = "pure noise" (detrended DD)
# ============================================

DD_all = DD_final.copy()       # [nEpoch x nSat]
t_sec  = t2.copy()             # [nEpoch], seconds of day
nEpoch, nSat = DD_all.shape
segment_len = 120.0            # [s] 120-second segments
# This will hold the detrended residuals (pure noise)
DD_pure = np.full_like(DD_all, np.nan)
for j in range(nSat):
    dd_j = DD_all[:, j]

    # indices where this satellite actually has data
    valid_idx = np.where(np.isfinite(dd_j) & np.isfinite(t_sec))[0]
    if valid_idx.size < 2:
        continue  # not enough data for this satellite

    # Walk through valid epochs in 120 s blocks
    k0 = 0
    while k0 < len(valid_idx):
        start_epoch = valid_idx[k0]
        t0 = t_sec[start_epoch]

        # all valid indices whose time is within 120 s of t0
        seg_mask = (t_sec[valid_idx] - t0) <= segment_len
        seg_local_idx = np.where(seg_mask)[0]

        if seg_local_idx.size < 2:
            break  # not enough points in last segment

        seg_valid_idx = valid_idx[seg_local_idx]   # actual epoch indices
        t_seg = t_sec[seg_valid_idx]               # [s]
        dd_seg = dd_j[seg_valid_idx]               # [m]

        # center time for numerical stability
        t_mean = np.mean(t_seg)
        t_cent = t_seg - t_mean

        # degree-1 polynomial fit: dd ≈ a * t + b
        coeffs = np.polyfit(t_cent, dd_seg, deg=1)
        fit_seg = np.polyval(coeffs, t_cent)

        # pure noise = dd - polynomial trend
        noise_seg = dd_seg - fit_seg

        # write back into full matrix
        DD_pure[seg_valid_idx, j] = noise_seg

        # move to next segment start
        k0 = seg_local_idx[-1] + 1

# ============================================
# Example window plot: polynomial trend vs pure noise
# Using same time window (e.g. 8.50–8.60 h)
# ============================================
# ===============================================
# DD_final + 120s polynomial fits  (2 SUBPLOTS)
# ===============================================

sat = col_other         
t_sec = t2               
DD_final_pair = DD_final[:, sat]
# -------------------------------
# 1) Window selection
# -------------------------------
valid = np.isfinite(DD_final_pair)
valid_hours = time_hours[valid]

t_min = valid_hours[0] + 0.05
t_max = min(valid_hours[-1], t_min + 0.33)

mask = (
    (time_hours >= t_min) &
    (time_hours <= t_max) &
    np.isfinite(DD_final_pair)
)

t_win     = time_hours[mask]
t_win_sec = t_sec[mask]
dd_win    = DD_final_pair[mask]
# -------------------------------
# 2) Polynomial fitting
# -------------------------------
segment_len = 120.0    
poly_t_segments  = []
poly_dd_segments = []
noise_t_segments = []
noise_val_segments = []

start_idx = 0
while start_idx < len(t_win_sec):
    t0 = t_win_sec[start_idx]
    seg_mask = (t_win_sec - t0) <= segment_len
    seg_idx  = np.where(seg_mask)[0]

    if seg_idx.size < 2:
        break

    seg_start = seg_idx[0]
    seg_end   = seg_idx[-1]

    t_seg     = t_win[seg_start:seg_end+1]
    t_seg_sec = t_win_sec[seg_start:seg_end+1]
    dd_seg    = dd_win[seg_start:seg_end+1]

    t_mean = np.mean(t_seg_sec)
    t_cent = t_seg_sec - t_mean

    coeffs  = np.polyfit(t_cent, dd_seg, 1)
    fit_seg = np.polyval(coeffs, t_cent)
    noise_seg = dd_seg - fit_seg

    poly_t_segments.append(t_seg)
    poly_dd_segments.append(fit_seg)
    noise_t_segments.append(t_seg)
    noise_val_segments.append(noise_seg)

    start_idx = seg_end + 1

plt.figure(figsize=(12, 7))
plt.subplot(2, 1, 1)
# DD_final points
plt.plot( t_win, dd_win, "b.", markersize=3, label=f"{gnss_letter}{sat+1:02d} DD_final")
# Polynomial fits
for k, (t_seg, f_seg) in enumerate(zip(poly_t_segments, poly_dd_segments)):
    label = "120 s polynomial fit" if k == 0 else None
    plt.plot(t_seg, f_seg, "r-", linewidth=2, label=label)

# plt.title(r"$\mathbf{DD}_{\mathbf{final}}$  with 120 s Polynomial Fits",  fontsize=14, fontweight='bold', fontstyle='italic')
plt.ylabel(r"$\mathbf{DD}_{\mathbf{final}}$  (" + mySignal + ") [m]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.legend(fontsize=10)

# ====================================================
# SUBPLOT 2 — Noise = DD_final – polynomial
# ====================================================
plt.subplot(2, 1, 2)

noise_t_all = np.concatenate(noise_t_segments)
noise_v_all = np.concatenate(noise_val_segments)
plt.plot(noise_t_all, noise_v_all, "b.", markersize=3)
plt.axhline(0, color='black', linewidth=0.8)
# plt.title("Detrended Noise (DD_final − Polynomial)",fontsize=14, fontweight='bold', fontstyle='italic')
plt.xlabel("GPS Time [hours]",fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel(r"$\Delta \mathbf{DD}_{\mathbf{final}}$ [m]",fontsize=12, fontweight='bold', fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.tight_layout()
plt.show()

# ============================================================
#                        Step 2
#   LEFT  = C/N0 vs time (with 120 s mean segments)
#   RIGHT = ΔDD vs time (full session)
# ============================================================

sat = col_other
segment_len = 120.0       # seconds
t_sec = t2
# C/N0 values for chosen satellite & signal at SEP1
CN0_sig_sep1 = CN0_2_cut[:, :, sigIndex]
cn0_sat = CN0_sig_sep1[:, sat]
ref_sat=col_ref


plt.figure(figsize=(14, 5))

# ------------------------------------------------------------
#  Define the time window from DD_final 
# ------------------------------------------------------------
DD_final_pair = DD_final[:, sat]      # or DD_final_pair, same column
valid = np.isfinite(DD_final_pair)
valid_hours = time_hours[valid]

t_min = valid_hours[0] + 0.05
t_max = min(valid_hours[-1], t_min + 0.33)

# mask for this window
mask_win = (time_hours >= t_min) & (time_hours <= t_max)

# windowed C/N0 data
cn0_sat = CN0_sig_sep1[:, sat]
mask_cn0 = mask_win & np.isfinite(cn0_sat)

t_zoom = time_hours[mask_cn0]
t_zoom_sec = t2[mask_cn0]
cn0_zoom = cn0_sat[mask_cn0]

# ------------------------------------------------------------
# LEFT SUBPLOT: C/N0 vs time + orange 120 s means
# ------------------------------------------------------------
plt.subplot(1, 2, 1)
plt.plot(t_zoom,cn0_zoom,color='blue',linewidth=1.2,label=f"{gnss_letter}{sat+1:02d}")
segment_len = 120.0
start_idx = 0
first_seg = True
while start_idx < len(t_zoom_sec):
    t0 = t_zoom_sec[start_idx]
    seg_mask = (t_zoom_sec - t0) <= segment_len
    seg_idx = np.where(seg_mask)[0]

    if seg_idx.size < 2:
        break
    t_seg_hr = t_zoom[seg_idx]
    cn0_seg  = cn0_zoom[seg_idx]
    cn0_mean = np.nanmean(cn0_seg)
    plt.hlines( cn0_mean, xmin=t_seg_hr[0],xmax=t_seg_hr[-1],color='orange',linewidth=2.2,label="120 s mean C/N0" if first_seg else None)

    first_seg = False
    start_idx = seg_idx[-1] + 1
# plt.title(  "C/N0 with 120-s Segment Means", fontsize=14, fontweight='bold', fontstyle='italic')
plt.xlabel( "GPS Time [hours]",fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel( f"C/N0 ({mySignal}) [dB Hz]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
# LEGEND stays normal font style, as you screamed  
plt.legend(loc="upper right", fontsize=10)
plt.grid(True, linestyle='--', alpha=0.4)
plt.xlim(t_min, t_max)
# ------------------------------------------------------------
# RIGHT SUBPLOT: deltaDD (noise) vs time (full session)
# ------------------------------------------------------------
plt.subplot(1, 2, 2)
dd_sat = DD_pure[:, sat]  # detrended DD residuals
plt.plot(time_hours, dd_sat,
         color='blue', linewidth=1.2,
         label=f"{gnss_letter}{sat+1:02d} (ref {gnss_letter}{ref_sat+1:02d})")

plt.xlabel("GPS Time [hours]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel(f"ΔDD ({mySignal}) [m]", fontsize=12, fontweight='bold', fontstyle='italic')
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.legend(fontsize=10, loc="upper right")
valid = np.isfinite(DD_chk_pair)
xmin = time_hours[valid].min()
xmax = time_hours[valid].max()
plt.xlim(xmin, xmax)
plt.tight_layout()
plt.show()


# ============================================
#                  Step 3
# Figure with 3 subplots for one satellite
# 1) DD + polynomial fits
# 2) Noise = DD - polynomial
# 3) C/N0 vs time
# ============================================
segment_len = 120.0       # [s]
t_sec = t2                # [nEpoch]

# DD for chosen sat and refsat
dd_sat  = DD_final[:, sat]                 # satellite of interest
dd_ref  = DD_final[:, ref_sat]             # reference satellite DD (for plotting only)
# C/N0 for chosen sat & refsat at SEP1
CN0_sig_sep1 = CN0_2_cut[:, :, sigIndex]   # [nEpoch x nSat]
cn0_sat      = CN0_sig_sep1[:, sat]
cn0_ref      = CN0_sig_sep1[:, ref_sat]

# ---------- Time window: from 8.5 h to last valid epoch ----------
t_min = 8.5
t_max = np.nanmax(time_hours[np.isfinite(dd_sat) | np.isfinite(cn0_sat)])

mask = (
    (time_hours >= t_min) &
    (time_hours <= t_max) &
    np.isfinite(dd_sat) &
    np.isfinite(cn0_sat))
t_win      = time_hours[mask]
t_win_sec  = t_sec[mask]
dd_win     = dd_sat[mask]
cn0_win    = cn0_sat[mask]
cn0_ref_win = cn0_ref[mask]
if t_win.size < 2:
    raise RuntimeError("Time window has too few valid samples – check data.")
# ---------- 120-s polynomial fits over entire window ----------
poly_t_segments    = []
poly_dd_segments   = []
noise_t_segments   = []
noise_val_segments = []
start_idx = 0

while start_idx < len(t_win_sec):
    t0 = t_win_sec[start_idx]
    seg_mask = (t_win_sec - t0) <= segment_len
    seg_idx = np.where(seg_mask)[0]

    if seg_idx.size < 2:
        break
    seg_start = seg_idx[0]
    seg_end   = seg_idx[-1]

    t_seg      = t_win[seg_start:seg_end+1]
    t_seg_sec  = t_win_sec[seg_start:seg_end+1]
    dd_seg     = dd_win[seg_start:seg_end+1]

    # center time for numerical stability
    t_mean = np.mean(t_seg_sec)
    t_cent = t_seg_sec - t_mean

    # linear polynomial fit
    coeffs   = np.polyfit(t_cent, dd_seg, deg=1)
    fit_seg  = np.polyval(coeffs, t_cent)

    noise_seg = dd_seg - fit_seg

    poly_t_segments.append(t_seg)
    poly_dd_segments.append(fit_seg)
    noise_t_segments.append(t_seg)
    noise_val_segments.append(noise_seg)

    start_idx = seg_end + 1

# Flatten noise segments for middle subplot
noise_t_all = np.concatenate(noise_t_segments)
noise_v_all = np.concatenate(noise_val_segments)

# ============================================
# PLOT: 3 SUBPLOTS
#  ============================================
plt.figure(figsize=(14, 9))
# -------------------------------------------------
# 1) DD time series + polynomials (top)
# -------------------------------------------------
plt.subplot(3, 1, 1)

plt.plot(t_win, dd_win,
         color='blue', linewidth=1.0,
         label=f"{gnss_letter}{sat+1:02d}, ref {gnss_letter}{ref_sat+1:02d}")
plt.plot(t_win, dd_ref[mask], color='tab:orange', linewidth=1.0)

for idx, (t_seg, p_seg) in enumerate(zip(poly_t_segments, poly_dd_segments)):
    plt.plot(t_seg, p_seg,color='red', linewidth=2.0,  label="Polynomial (120 s)" if idx == 0 else None)
plt.ylabel(f"DD ({mySignal}) [m]", fontsize=12, fontweight='bold', fontstyle='italic')
# plt.title("DD time series and 120 s polynomials",fontsize=14, fontweight='bold', fontstyle='italic')
valid = np.isfinite(DD_chk_pair)
xmin = time_hours[valid].min()
xmax = time_hours[valid].max()
plt.xlim(xmin, xmax)
plt.grid(True)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.legend()

# -------------------------------------------------
# 2) Noise = DD − polynomial (middle)
# -------------------------------------------------
plt.subplot(3, 1, 2)

plt.plot(noise_t_all, noise_v_all,color='blue', linewidth=1.0)
plt.axhline(0, color='black', linewidth=0.7)
plt.ylabel("ΔDD [m]",fontsize=12, fontweight='bold', fontstyle='italic')
# plt.title("ΔDD after trend removal (noise)",fontsize=14, fontweight='bold', fontstyle='italic')
valid = np.isfinite(DD_chk_pair)
xmin = time_hours[valid].min()
xmax = time_hours[valid].max()
plt.xlim(xmin, xmax)
plt.grid(True)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')

# -------------------------------------------------
# 3) C/N0 vs time for sat and ref_sat (bottom)
# -------------------------------------------------
plt.subplot(3, 1, 3)

plt.plot(t_win, cn0_win,color='blue', linewidth=1.0,label=f"{gnss_letter}{sat+1:02d}")
plt.plot(t_win, cn0_ref_win, color='orange', linewidth=1.0,label=f"{gnss_letter}{ref_sat+1:02d}")
plt.xlabel("GPS time [hours]",fontsize=12, fontweight='bold', fontstyle='italic')
plt.ylabel(f"C/N0 ({mySignal}) [dB Hz]",fontsize=12, fontweight='bold', fontstyle='italic')
# plt.title("C/N0 vs time",fontsize=14, fontweight='bold', fontstyle='italic')
plt.grid(True)
plt.legend()

valid = np.isfinite(DD_chk_pair)
xmin = time_hours[valid].min()
xmax = time_hours[valid].max()
plt.xlim(xmin, xmax)
plt.xticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.yticks(fontsize=11, fontweight='bold', fontstyle='italic')
plt.tight_layout()
plt.show()

# ============================================================
#                     Step 4
# Estimate model parameter a from sigma_DD vs C/N0
# ============================================================
# -----------------------------
# Build seg_std_dd, seg_mean_cn0
# -----------------------------
nEpoch, nSat = DD_final.shape
segment_size = 120                         # epochs per segment (matches MATLAB)
nSegments    = int(np.ceil(nEpoch / segment_size))
# std(delta DD) and mean C/N0 per (satellite, segment)
seg_std_dd   = np.full((nSat, nSegments), np.nan)
seg_mean_cn0 = np.full((nSat, nSegments), np.nan)

# C/N0 for chosen signal at SEP1
CN0_sig_sep1 = CN0_2_cut[:, :, cn0Index]   # [nEpoch x nSat]
for sat in range(nSat):
    col_dd  = DD_final[:, sat]            # final DD residuals for this satellite
    col_cn0 = CN0_sig_sep1[:, sat]        # corresponding C/N0

    seg_id = 0
    for start_idx in range(0, nEpoch, segment_size):
        end_idx = min(start_idx + segment_size, nEpoch)

        segment_dd   = col_dd[start_idx:end_idx]
        segment_cn0  = col_cn0[start_idx:end_idx]
        x_segment_hr = t2[start_idx:end_idx] / 3600.0   # time in hours

        # valid where both DD and C/N0 exist
        valid = np.isfinite(segment_dd) & np.isfinite(segment_cn0)

        if np.sum(valid) > 1:
            x = x_segment_hr[valid]
            y = segment_dd[valid]

            # degree-1 polynomial fit over time in this segment
            coeffs = np.polyfit(x, y, 1)
            y_fit  = np.polyval(coeffs, x)

            # residuals ΔDD = DD − polynomial
            residuals = y - y_fit

            # store std(ΔDD) and mean C/N0 for this sat & segment
            seg_std_dd[sat, seg_id]   = np.nanstd(residuals, ddof=1)      # MATLAB style
            seg_mean_cn0[sat, seg_id] = np.nanmean(segment_cn0[valid])

        seg_id += 1

print("seg_std_dd shape   :", seg_std_dd.shape)
print("seg_mean_cn0 shape :", seg_mean_cn0.shape)
# -----------------------------
# Model parameter estimation 
# -----------------------------
raw_std_matrix  = seg_std_dd
raw_cn0_matrix  = seg_mean_cn0
# masks for NaNs
valid_std_mask  = ~np.isnan(raw_std_matrix)
valid_cn0_mask  = ~np.isnan(raw_cn0_matrix)
# both std and C/N0 must be valid
combined_valid_mask = valid_std_mask & valid_cn0_mask
# flatten matrices
std_vector_all  = raw_std_matrix.ravel()
cn0_vector_all  = raw_cn0_matrix.ravel()
valid_index_vec = combined_valid_mask.ravel()
# select valid entries
std_observed_raw        = std_vector_all[valid_index_vec]
cn0_raw_observation     = cn0_vector_all[valid_index_vec]

print(f"Initial valid samples (non-NaN): {std_observed_raw.size}")

# additional filtering: positive std and reasonable C/N0
std_observed_filtered        = []
cn0_filtered_observation     = []
lower_cn0_limit = 20.0   # dB-Hz
upper_cn0_limit = 60.0   # dB-Hz
for current_std, current_cn0 in zip(std_observed_raw, cn0_raw_observation):
    if (current_std > 0 and
        lower_cn0_limit <= current_cn0 <= upper_cn0_limit):
        std_observed_filtered.append(current_std)
        cn0_filtered_observation.append(current_cn0)

std_observed_filtered    = np.array(std_observed_filtered)
cn0_filtered_observation = np.array(cn0_filtered_observation)

print(f"Filtered valid samples (positive std, "f"C/N0 within [{lower_cn0_limit}, {upper_cn0_limit}]): "
    f"{std_observed_filtered.size}")

# if filtering killed everything, fall back to raw
if std_observed_filtered.size == 0:
    std_observed = std_observed_raw
    cn0_observed = cn0_raw_observation
    print("Warning: filtered set empty, reverting to raw valid samples.")
else:
    std_observed = std_observed_filtered
    cn0_observed = cn0_filtered_observation

# variance model: σ = a * 10^(-(C/N0 - 45)/20)
def sigma_from_cn0(parameter_a, inpt_cn0):
    return parameter_a * 10.0 ** (-(inpt_cn0 - 45.0) / 20.0)

# closed-form LS for one parameter:
#  minimize Σ (σ_i − a f_i)² → a = (Σ σ_i f_i)/(Σ f_i²)
f_vals = 10.0 ** (-(cn0_observed - 45.0) / 20.0)
num    = np.sum(std_observed * f_vals)
den    = np.sum(f_vals**2)
a_estimated = num / den
print("Estimated a value:")
print(a_estimated)
print(f"[Task 2 - Part 2] Estimated variance model parameter a = "
    f"{a_estimated:.6f} using {std_observed.size} samples.")
# -----------------------------
# 2) Plot std(delta DD) vs C/N0 with fitted model
# -----------------------------
cn0_min_value = 20.0
cn0_max_value = 50.0
cn0_step      = 0.5

cn0_values_vec     = np.arange(cn0_min_value, cn0_max_value + cn0_step, cn0_step)
sigma_model_values = sigma_from_cn0(a_estimated, cn0_values_vec)

print(f"Model curve evaluated for {cn0_values_vec.size} C/N0 grid points.")

# collect all (C/N0, sigma) from seg_mean_cn0 / seg_std_dd
no_satellites, no_segments = seg_std_dd.shape

all_cn0_values   = []
all_sigma_values = []

for sat in range(no_satellites):
    for seg in range(no_segments):
        current_cn0   = seg_mean_cn0[sat, seg]
        current_sigma = seg_std_dd[sat, seg]

        if not np.isnan(current_cn0) and not np.isnan(current_sigma):
            all_cn0_values.append(current_cn0)
            all_sigma_values.append(current_sigma)

all_cn0_values   = np.array(all_cn0_values)
all_sigma_values = np.array(all_sigma_values)

print(
    "Total valid (C/N0, sigma) points from all satellites: "
    f"{all_cn0_values.size}"
)

plt.figure(figsize=(8, 6))

# --- plots ---
plt.plot(
    cn0_values_vec,
    sigma_model_values,
    "r-",
    linewidth=1.7,
    label="Fitted variance model"
)

plt.plot(
    all_cn0_values,
    all_sigma_values,
    "b.",
    markersize=5,
    label="Segments"
)

# --- axes styling (bold + italic like your other plots) ---
plt.xlabel("C/N_0 (dB-Hz)", fontsize=12, fontweight="bold", fontstyle="italic")
plt.ylabel(
    r"$\boldsymbol{\sigma}_{\boldsymbol{\Delta DD}}$ (" + mySignal + ") [m]",
    fontsize=12,
    fontweight="bold",
    fontstyle="italic")

plt.grid(True, linestyle="--", alpha=0.4)
plt.xticks(fontsize=11, fontweight="bold", fontstyle="italic")
plt.yticks(fontsize=11, fontweight="bold", fontstyle="italic")
# plt.ylim(0, 0.05)
# --- legend: keep default style (NO bold/italic changes) ---
model_legend_str = rf"${a_estimated:.4f} \cdot 10^{{-\frac{{(C/N_0 - 45)}}{{20}}}}$"
plt.legend([model_legend_str, "Segments"], loc="upper right")

plt.tight_layout()
plt.show()

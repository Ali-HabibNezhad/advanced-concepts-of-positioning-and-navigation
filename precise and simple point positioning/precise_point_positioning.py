#-------------------------------------Name: ALI HABIB NEZHAD,   ---------------------------#
# -----------------------------Exercise: Precise Point Positioning ------------------------------#
#--------------------------------------Date: 8. Nov 2025------------------------------------------#

# ==============================================================================
# ----------------------------------PArt A -------------------------------------
# ==============================================================================
import numpy as np
import h5py
import matplotlib.pyplot as plt
import os
print("\n" + "="*60)

#------------Loading the data 
mat_file_path = r"D:\1- COURSE\1- Second WISE2025\2- Advanced Concepts for Positioning and Navigation (Schön)\LAB\Exercise_1_Precise_Point_Positioning\Exercise_1_Precise_Point_Positioning\ACPN_PPP_data.mat"

with h5py.File(mat_file_path, 'r') as f:

    time = f['TIME'][:]              # [:] loads the data into memory  1800x1
    # Observation data (OMC = Observed-Minus-Computed)
    code_obs = f['OMC']['CODE'][:]      #1800x32 double
    phas_obs = f['OMC']['PHAS'][:]      ## same as OMC.PHAS in MATLAB

    # Satellite position data
    sat_x = f['SATPOS']['X'][:]         #32x1800 double
    sat_y = f['SATPOS']['Y'][:]
    sat_z = f['SATPOS']['Z'][:]
    sat_elev = f['SATPOS']['ELEV'][:]
    sat_azi = f['SATPOS']['AZI'][:]

    # Troposphere mapping function data
    mfw = f['MFW'][:]            #1800x32 

    # the number of satellites is the first dimension, we transpose.
    if code_obs.shape[0] < code_obs.shape[1]:
        time = time.T
        code_obs = code_obs.T
        phas_obs = phas_obs.T
        sat_x = sat_x.T
        sat_y = sat_y.T
        sat_z = sat_z.T
        sat_elev = sat_elev.T
        mfw = mfw.T
        sat_azi = sat_azi.T

# ---  Define constants and a-priori values 

c = 299792458.              # Speed of light (m/s)
sigma_code = 3.             # Standard deviation for code is 3 meters
sigma_phase = 0.003         # Standard deviation for phase is 3 millimeters

#  receiver coordinates 
X0 = 3800689.4257
Y0 = 882077.6724
Z0 = 5028791.5720
reciever_pos_0  = np.array([X0, Y0, Z0])

# ==============================================================================
# --- --------------------Select the Processing Window -------------------------
# ==============================================================================
print("\n" + "="*60)
print("\n---  Selecting the 4-hour Processing Window ---")

#-----------Verification with plot in file
# my_epoch = 1
# -------- Define Your Starting Epoch 
my_epoch = 939
start_epoch = my_epoch 
start_index = start_epoch - 1 

# -------Define the Window Size 
sample_rate = 30  
duration_hours = 4              # We need to process 4 hours of data
num_epoch_total = int((duration_hours * 3600) / sample_rate)
end_index = start_index + num_epoch_total
print(end_index)
# -------Slice all the data arrays to create subsets 
time_subset = time[start_index:end_index]
code_obs_subset = code_obs[start_index:end_index, :]
phas_obs_subset = phas_obs[start_index:end_index, :]
sat_x_subset = sat_x[start_index:end_index, :]
sat_y_subset = sat_y[start_index:end_index, :]
sat_z_subset = sat_z[start_index:end_index, :]
sat_elev_subset = sat_elev[start_index:end_index, :]
sat_azi_subset = sat_azi[start_index:end_index, :]
mfw_subset = mfw[start_index:end_index, :]

# -------Check the first and last timestamps 
first_timeRecord = time_subset[0, 0]
last_timeRecord = time_subset[-1, 0]   
duration_sec = last_timeRecord - first_timeRecord + sample_rate 

print(f"The time of starting  observation: {first_timeRecord / 3600:.3f} hours")
print(f"the time of finishing observation: {last_timeRecord / 3600:.3f} hours")
print(f"Total duration of observation: {duration_sec / 3600:.3f} hours")

#-------- Assign One Ambiguity Per Visible Satellite 

print("\n" + "="*60)
print("\n---  Assigning one ambiguity per visible satellite ---")

num_epochs, num_sats = phas_obs_subset.shape    #   480 *32
# np.savetxt("phas_obs_subset.txt", phas_obs_subset, fmt="%.3f")
# print("File saved in:", os.getcwd())
is_sat_visible = ~np.all(np.isnan(phas_obs_subset), axis=0)     
# print("is_sat_visible",is_sat_visible)
N_amb = np.sum(is_sat_visible)  

# --- Create a s map for satellite index to ambiguity index -- It will look like {sat_indx: amb_indx, ...}
# e.g., {0: 0, 2: 1, 3: 2, 5: 3, ...} if sats 1 and 4 are not visible.
sat_to_amb_map = {}                 
# amb_indx = 1
amb_indx = 0
for sat_indx in range(num_sats):
    if is_sat_visible[sat_indx]:
        sat_to_amb_map[sat_indx] = amb_indx
        amb_indx += 1

print(f"satellite number equal to {sat_indx+1}, and the ambiquity number equals to {amb_indx+1} ")

# --- Create the full 'ambiguity_map' matrix 

ambiguity_map = np.full((num_epochs, num_sats), np.nan)
for sat_indx, amb_indx in sat_to_amb_map.items():   # loop through visible sat For each visible satellite, find where it has observations
    has_obs_for_sat = ~np.isnan(phas_obs_subset[:, sat_indx])
    # Assign its unique ambiguity index (plus 1, to be 1-based) to those locations
    ambiguity_map[has_obs_for_sat, sat_indx] = amb_indx + 1
print("\n ambiguity_map",ambiguity_map.shape)      #480x32
print("\n satellite ambiguity number(strart from zero, must add +1):",sat_to_amb_map) 
# np.savetxt(r"D:\1- COURSE\1- Second WISE2025\2- Advanced Concepts for Positioning and Navigation (Schön)\LAB\Exercise_1_Precise_Point_Positioning\ambiguity_map.txt", ambiguity_map, fmt="%.f")
# print("File saved in:", os.getcwd())
print(f"\n Found {N_amb} unique satellites visible in the specific time of observaton")

# ==============================================================================
# ------------------------------------------------------------------------------
# -------------- Phase 1: Preparing for Static PPP Solution -----------------
# ------------------------------------------------------------------------------
# ==============================================================================
print("\n" + "="*60)
print("\n-------- Preparing for Static PPP Solution ---------")

# --------Define the parameter vector for STATIC mode 

N_coords = 3      # dX, dY, dZ (one set for the whole period)
N_clocks = num_epochs # One receiver clock error per epoch 480
N_tropo = 4       # One ZPD parameter per hour

# The parameters we will solve for in th main systm are coords, tropo, and ambiguities.
N_params_static = N_coords + N_tropo + N_amb
print(f"Static solution will solve for {N_params_static} global parameters and {N_clocks} clock params")
print(f"Global Parameters: {N_coords} (coords) + {N_tropo} (tropo) + {N_amb} (ambiguities)")

# -------Set up the main processing 
A_list = []
P_list = []
l_list = []
used_sat_in_epoch = [] 
print(f"--\nStarting epoch-wise processing for {num_epochs} epochs---")

for j in range(num_epochs): 
    # -------Identify USED satellites for this epoch 
    valid_sats_indices = []
    for s in range(num_sats):
        has_obs = ~np.isnan(code_obs_subset[j, s])
        if has_obs:
            valid_sats_indices.append(s)     
    k = len(valid_sats_indices) 
    used_sat_in_epoch.append(k)

    if k == 0:      # If no satellites are visible, skip to the next epoch
        A_list.append(None) 
        P_list.append(None)
        l_list.append(None)
        continue

    # --------Form the observed-minus-computed vector l_j (Delta L)  
    l_j = np.zeros((2 * k, 1))
    l_j[:k, 0] = code_obs_subset[j, valid_sats_indices]
    l_j[k:, 0] = phas_obs_subset[j, valid_sats_indices]

    # ---------Design Matrix A_j for STATIC mode 
    A_j = np.zeros((2 * k, N_params_static + 1)) 
    for i, s in enumerate(valid_sats_indices):      # index from 0 to ,,, and sat
        # Calculate geometric distance 
        sat_pos = np.array([sat_x_subset[j, s], sat_y_subset[j, s], sat_z_subset[j, s]])
        dist = np.sqrt((sat_pos[0] - reciever_pos_0 [0])**2+(sat_pos[1] - reciever_pos_0 [1])**2+(sat_pos[2] - reciever_pos_0 [2])**2)
        
        # Line-of-sight unit vector components (sx, sy, sz)
        sx = (sat_pos[0] - X0) / dist
        sy = (sat_pos[1] - Y0) / dist
        sz = (sat_pos[2] - Z0) / dist
        
        # ------- A_j
        A_j[i, 0] = -sx  # dX
        A_j[i, 1] = -sy  # dY
        A_j[i, 2] = -sz  # dZ
        A_j[i + k, 0] = -sx # for phase obs
        A_j[i + k, 1] = -sy
        A_j[i + k, 2] = -sz

        # Determine whch hour this epoch belngs to (0, 1, 2, or 3)
        hour_index = int(time_subset[j, 0] / 3600) - int(time_subset[0, 0] / 3600)
        tropo_col_index = N_coords + hour_index
        # Mapping function value for this satellite
        mfw_val = mfw_subset[j, s]
        A_j[i, tropo_col_index] = mfw_val   
        A_j[i + k, tropo_col_index] = mfw_val
        
        # This is for PHASE observations ONLY. Code part is 0.
        amb_indx = sat_to_amb_map[s] # Get the ambguity index for this satellite
        amb_col_index = N_coords + N_tropo + amb_indx
        A_j[i + k, amb_col_index] = 1.
        
    #Partial derivative for Receiver Clock (1 column at the end),This is a epoch-specific parameter.
    clock_col_index = N_params_static
    A_j[:, clock_col_index] = 1.0

    # -----Form the Weight Matrix 'P_j' 
    P_j = np.zeros((2 * k, 2 * k))
    for i, s in enumerate(valid_sats_indices):
        elev = sat_elev_subset[j, s]
        
        # Weight for code observation
        P_j[i, i] = (np.sin(elev)**2) / (sigma_code**2)
        # Weight for phase observation
        P_j[i + k, i + k] = (np.sin(elev)**2) / (sigma_phase**2)

    # ------ Store the matrices for this epoch 
    A_list.append(A_j)
    P_list.append(P_j)
    l_list.append(l_j)        #OMC = l - f(x_0) = deltal

print("A_mtarix", A_j.shape)
print("Weight_Matrix", P_j.shape)
print("observed-minus-computed vector", l_j.shape)

# =================================================================================
# --------------Static: Solve using the One-Step/ Batch Method --------------------
# =================================================================================
print("\n" + "="*60)
print("\n---  Static: Solving static PPP using the One-Step / Batch method ---")

# -------dimensions of the total problem 
N_total_params = N_params_static + num_epochs
total_obs_count = sum(2 * k for k in used_sat_in_epoch if k > 0)

# --- ----Construct the  A_total and l_total matrices 
A_total = np.zeros((total_obs_count, N_total_params))
l_total = np.zeros((total_obs_count, 1))

current_row = 0
for j in range(num_epochs):
    if A_list[j] is None:
        continue
    k = used_sat_in_epoch[j]
    num_sat_row_epoch = 2 * k
    A_j = A_list[j]
    l_j = l_list[j]
    
    # Place Global part (coords, tropo, ambs)
    A_total[current_row : current_row + num_sat_row_epoch, :N_params_static] = A_j[:, :N_params_static]
    
    # Place Clock part for this epoch 'j' in its unique column
    clock_col_in_A_j = N_params_static
    col_st_plus_clck = N_params_static + j
    A_total[current_row : current_row + num_sat_row_epoch, col_st_plus_clck] = A_j[:, clock_col_in_A_j]   # one colum for each j introduced

    # Place the l_j vector into the giant l_total vector
    l_total[current_row : current_row + num_sat_row_epoch, :] = l_j

    current_row += num_sat_row_epoch

print("A_total", A_total.shape)
print ("observation lenght",l_total.shape)

# -------Construct the P_total weight matrix 
from scipy.linalg import block_diag
P_blocks = [p for p in P_list if p is not None]     # remove all non
P_total = block_diag(*P_blocks)
print(f"\n P_total matrix constructed with shape: {P_total.shape}")

# -------Form and Solve the Total Normal Equations 
N_total_batch = A_total.T @ P_total @ A_total
dx_batch_static = np.linalg.inv(N_total_batch)@ A_total.T @ P_total @ l_total
Qxx_bar_batch_static = np.linalg.inv(N_total_batch)

# print("dx_batch_static",dx_batch_static.shape)    #505x1
print("\n--- Static One-Step / Batch Solution Results ---")
dx_static_batch_globals = dx_batch_static[:N_params_static]     #  25x1
std_devs_static_batch_globals = np.sqrt(np.diag(Qxx_bar_batch_static)[:N_params_static])   #25x25

dx_coords = dx_static_batch_globals[:3].flatten()     # 3 first are coordinate
std_coords = std_devs_static_batch_globals[:3]        # 3 first are Std for coordinate
print(f"\nCoordinate Corrections (dX, dY, dZ) [m]:")
print(f"  dX: {dx_coords[0]:.4f} ± {std_coords[0]:.4f}")
print(f"  dY: {dx_coords[1]:.4f} ± {std_coords[1]:.4f}")
print(f"  dZ: {dx_coords[2]:.4f} ± {std_coords[2]:.4f}")

final_pos_static_batch = reciever_pos_0  + dx_coords
print(f"\nFinal Estimated Position  by one-step(batch) method (X, Y, Z) [m]:")
print(f"  X: {final_pos_static_batch[0]:.4f}")
print(f"  Y: {final_pos_static_batch[1]:.4f}")
print(f"  Z: {final_pos_static_batch[2]:.4f}")

# =========================================================================================
# ------------ Static: Solve using Pre-elimination/Back-substitution Method ---------------
# =========================================================================================
print("\n" + "="*60)
print("--- Static: Solving static PPP using pre-elimination/back-substitution ---")

N_total_reduced = np.zeros((N_params_static, N_params_static))
n_total_reduced = np.zeros((N_params_static, 1))

N_ge_list = []          # global epoch
N_ee_list = []          ## epoch epoch
n_e_list  = []
for j in range(num_epochs):
    # Skip epochs with no useful data
    if A_list[j] is None:
        N_ge_list.append(None)
        N_ee_list.append(None)
        n_e_list.append(None)
        continue
    # Retrieve the fundamental matrices for each epoch(j)
    A_j = A_list[j]
    P_j = P_list[j]
    l_j = l_list[j]
    
    # Partition A_j into global (g) and epoch-specific (e) parts
    clock_col_index = N_params_static
    A_g = A_j[:, :clock_col_index]
    A_e = A_j[:, clock_col_index].reshape(-1, 1)     #2n x 1
    # print("A_e.shape",A_e.shape)
    # Form all the necessary NEQ components for this epoch
    N_gg_j = A_g.T @ P_j @ A_g
    N_ge_j = A_g.T @ P_j @ A_e
    N_ee_j = A_e.T @ P_j @ A_e
    n_g_j  = A_g.T @ P_j @ l_j
    n_e_j  = A_e.T @ P_j @ l_j
    
    # Store the components that will be needed for the back-substitution pass
    N_ge_list.append(N_ge_j)
    N_ee_list.append(N_ee_j)
    n_e_list.append(n_e_j)
    # Form the reduced normal equations for this epoch
    N_eg_j = N_ge_j.T
    N_j_reduced = N_gg_j - N_ge_j @ np.linalg.inv(N_ee_j) @ N_eg_j
    n_j_reduced = n_g_j - N_ge_j  @ np.linalg.inv(N_ee_j) @ n_e_j
    # Add this epoch's information to the total accumulators
    N_total_reduced += N_j_reduced
    n_total_reduced += n_j_reduced

#------the global parameters.
dx_g_static = np.linalg.solve(N_total_reduced, n_total_reduced)
Qxx_g_static = np.linalg.inv(N_total_reduced) 
# ------ Back-substitution Pass 
print("\nStarting Back-substitution pass to solve for clock errors...")
# Initialize a list to store the final clock error for each epoch.
dx_e_static_list = []
for j in range(num_epochs):
    
    if N_ee_list[j] is None:
        dx_e_static_list.append(np.nan) # Append NaN for epochs with no solution
        continue   
    N_ge_j = N_ge_list[j]
    N_ee_j = N_ee_list[j]
    n_e_j = n_e_list[j]
    N_eg_j = N_ge_j.T
    
    # Apply the back-substitution:
    # dx_e = inv(N_ee) * (n_e - N_eg * dx_g)
    dx_e_j = np.linalg.inv(N_ee_j) @ (n_e_j - N_eg_j @ dx_g_static)
    # The result dx_e_j is a 1x1 matrix. We extract the single float value from it.
    dx_e_static_list.append(dx_e_j[0, 0])
# Convert the list of solved clock errors into a single NumPy array for easier use.
static_clock_errors = np.array(dx_e_static_list)

print("\n--- Pre-elimination/Back-substitution Results ---")
dx_coords_prelim = dx_g_static[:3].flatten()
std_coords_prelim = np.sqrt(np.diag(Qxx_g_static))[:3]
print(f"  dX: {dx_coords_prelim[0]:.4f} ± {std_coords_prelim[0]:.4f}")
print(f"  dY: {dx_coords_prelim[1]:.4f} ± {std_coords_prelim[1]:.4f}")
print(f"  dZ: {dx_coords_prelim[2]:.4f} ± {std_coords_prelim[2]:.4f}")

final_pos_static_Preel = reciever_pos_0  + dx_coords_prelim
print(f"\nFinal Estimated Position  by Preelimination method (X, Y, Z) [m]:")
print(f"  X: {final_pos_static_Preel[0]:.4f}")
print(f"  Y: {final_pos_static_Preel[1]:.4f}")
print(f"  Z: {final_pos_static_Preel[2]:.4f}")

# ==============================================================================
# ==============================================================================
# ------------------- PHASE 2: KINEMATIC PPP SOLUTION - --------------------
# ==============================================================================
# ==============================================================================
print("\n" + "="*60)
print("--- Preparing for Kinematic PPP Solution ---")

# ------ Define the parameter vector structure for KINEMATIC mode 
N_tropo = 4     
N_params_global_kin = N_tropo + N_amb      # Total number of global params (e.g., 4 + 18 = 22)
N_params_epoch_kin = 3 + 1                 # Total number of epoch params (3 coords + 1 clock = 4)

print(f"Kinematic Global Parameters per solution: {N_params_global_kin} (4 Tropo + {N_amb} Ambs)")
print(f"Kinematic Epoch-Specific Parameters per epoch: {N_params_epoch_kin} (3 Coords + 1 Clock)")

# -------------Prepare the epoch-wise matrices for the Kinematic model 
A_kin_list = []
for j in range(num_epochs):
    valid_sats_indices = []
    for s in range(num_sats):
        has_obs = ~np.isnan(code_obs_subset[j, s])
        if has_obs:
            valid_sats_indices.append(s)
    k = len(valid_sats_indices)    
    
    if k == 0:    # If no satellites are visible, store None and skip
        A_kin_list.append(None)
        continue

    # -----Initialize the design matrix for this epoch
    A_j_kin = np.zeros((2 * k, N_params_global_kin + N_params_epoch_kin))

    # --------Loop through the used satellits to fill the matrix
    for i, s in enumerate(valid_sats_indices):

        # -------Calculate line-of-sight vector components (sx, sy, sz)
        sat_pos = np.array([sat_x_subset[j, s], sat_y_subset[j, s], sat_z_subset[j, s]])
        dist = np.linalg.norm(sat_pos - reciever_pos_0)
        sx = (sat_pos[0] - X0) / dist
        sy = (sat_pos[1] - Y0) / dist
        sz = (sat_pos[2] - Z0) / dist

        # ----- GLOBAL parameter columns      
        # Troposphere columns (first 4 columns)
        hour_index = int(time_subset[j, 0] / 3600) - int(time_subset[0, 0] / 3600)
        tropo_col_index = hour_index
        mfw_val = mfw_subset[j, s]
        A_j_kin[i,     tropo_col_index] = mfw_val  # For code observation
        A_j_kin[i + k, tropo_col_index] = mfw_val  # For phase observation

        # Ambiguity columns (after tropo columns)
        amb_indx = sat_to_amb_map[s]
        amb_col_index = N_tropo + amb_indx
        A_j_kin[i + k, amb_col_index] = 1.0  # Only for phase observation

        # ----- EPOCH-SPECIFIC parameter columns
        
        coord_col_offset = N_params_global_kin
        A_j_kin[i,     coord_col_offset]     = -sx
        A_j_kin[i,     coord_col_offset + 1] = -sy
        A_j_kin[i,     coord_col_offset + 2] = -sz   # Coordinate columns (3 columns)
        A_j_kin[i + k, coord_col_offset]     = -sx
        A_j_kin[i + k, coord_col_offset + 1] = -sy
        A_j_kin[i + k, coord_col_offset + 2] = -sz

        # Clock column (the last column)
        clock_col_index = N_params_global_kin + 3
        A_j_kin[:, clock_col_index] = 1.        
    A_kin_list.append(A_j_kin)

# =========================================================================================
# ------------------- KINEMATIC : Pre-elimination / Back-substitution ---------------------
# =========================================================================================
print("\n" + "="*60)
print("--- Kinematic: Solving using Pre-elimination / Back-substitution ---")

# ----- 1Pre-elimination Pass: Solve for GLOBAL parameters (Tropo, Ambs) 
N_kin_reduced = np.zeros((N_params_global_kin, N_params_global_kin))
n_kin_reduced = np.zeros((N_params_global_kin, 1))

N_ge_kin_list = []
N_ee_kin_list = []
n_e_kin_list  = []
for j in range(num_epochs):
    if A_kin_list[j] is None:
        N_ge_kin_list.append(None)
        N_ee_kin_list.append(None)
        n_e_kin_list.append(None)
        continue
    A_j = A_kin_list[j]
    P_j = P_list[j]
    l_j = l_list[j]

    # Partition A_j into global (g) and epoch-specific (e) parts
    A_g = A_j[:, :N_params_global_kin]
    A_e = A_j[:, N_params_global_kin:]

    # Form normal equation components 
    N_gg_j = A_g.T @ P_j @ A_g
    N_ge_j = A_g.T @ P_j @ A_e
    N_ee_j = A_e.T @ P_j @ A_e
    n_g_j  = A_g.T @ P_j @ l_j
    n_e_j  = A_e.T @ P_j @ l_j
    
    # Store components for back-substitution
    N_ge_kin_list.append(N_ge_j)
    N_ee_kin_list.append(N_ee_j)
    n_e_kin_list.append(n_e_j)
    
    # Reduce and accumulate
    N_eg_j = N_ge_j.T
    N_ee_inv_j = np.linalg.inv(N_ee_j)
    N_j_reduced = N_gg_j - N_ge_j @ N_ee_inv_j @ N_eg_j
    n_j_reduced = n_g_j - N_ge_j @ N_ee_inv_j @ n_e_j
    
    N_kin_reduced += N_j_reduced
    n_kin_reduced += n_j_reduced

# Solve the reduced system for the global parameters
dx_g_kin = np.linalg.solve(N_kin_reduced, n_kin_reduced)
Qxx_g_kin = np.linalg.inv(N_kin_reduced)

# -------Back-substitution Pass: Solve for EPOCH-SPECIFIC parameters (Coords, Clock) 
print("------\nStarting Back-substitution pass to solve for epoch positions and clocks----")
kinematic_positions_prelim = []
kinematic_stds_prelim = []
kinematic_clock_errors = []
Q_ee_kin_list=[]
for j in range(num_epochs):
    if A_kin_list[j] is None:
        kinematic_positions_prelim.append([np.nan, np.nan, np.nan])
        kinematic_stds_prelim.append([np.nan, np.nan, np.nan])
        continue
    # Retrieve stored components
    N_ge_j = N_ge_kin_list[j]
    N_ee_j = N_ee_kin_list[j]
    n_e_j = n_e_kin_list[j]
    N_eg_j = N_ge_j.T
    N_ee_inv_j = np.linalg.inv(N_ee_j)

    # Solve for the epoch-specific parameter corrections for this epoch j
    dx_e_j = N_ee_inv_j @ (n_e_j - N_eg_j @ dx_g_kin)

    kinematic_clock_errors.append(dx_e_j[3, 0])   #for clock error plot
    # The dx_e_j vector contains [dX, dY, dZ, dClock] for epoch j
    dx_coords_j = dx_e_j[:3].flatten()
    
    # Calculate the final absolute position for epoch j
    final_pos_j = reciever_pos_0 + dx_coords_j
    kinematic_positions_prelim.append(final_pos_j)
    
    # Propagate covariances to get standard deviations for the epoch parameters
    Q_ee_j = N_ee_inv_j + N_ee_inv_j @ N_eg_j @ Qxx_g_kin @ N_ge_j @ N_ee_inv_j
    std_devs_e_j = np.sqrt(np.diag(Q_ee_j))
    std_coords_j = std_devs_e_j[:3]
    kinematic_stds_prelim.append(std_coords_j)
    Q_ee_kin_list.append(Q_ee_j)
kinematic_positions_prelim = np.array(kinematic_positions_prelim)
kinematic_stds_prelim = np.array(kinematic_stds_prelim)
kinematic_clock_errors = np.array(kinematic_clock_errors)   # for clock error plot

print("Back-substitution complete.")
print(f"\nFinal kinematic positions stored in 'kinematic_positions_prelim' (shape: {kinematic_positions_prelim.shape})")
print("\n--- Kinematic Pre-elimination Results : ---")
print("\nPosition for the FIRST epoch:")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_prelim[0, 0]:.4f}, {kinematic_positions_prelim[0, 1]:.4f}, {kinematic_positions_prelim[0, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_prelim[0, 0]:.4f}, {kinematic_stds_prelim[0, 1]:.4f}, {kinematic_stds_prelim[0, 2]:.4f}] m")
print("\nPosition for a MIDDLE epoch (epoch 2):")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_prelim[1, 0]:.4f}, {kinematic_positions_prelim[1, 1]:.4f}, {kinematic_positions_prelim[1, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_prelim[1, 0]:.4f}, {kinematic_stds_prelim[1, 1]:.4f}, {kinematic_stds_prelim[1, 2]:.4f}] m")
print("\nPosition for a MIDDLE epoch (epoch 3):")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_prelim[2, 0]:.4f}, {kinematic_positions_prelim[2, 1]:.4f}, {kinematic_positions_prelim[2, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_prelim[2, 0]:.4f}, {kinematic_stds_prelim[2, 1]:.4f}, {kinematic_stds_prelim[2, 2]:.4f}] m")
print("\nPosition for a MIDDLE epoch (epoch 4):")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_prelim[3, 0]:.4f}, {kinematic_positions_prelim[3, 1]:.4f}, {kinematic_positions_prelim[3, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_prelim[3, 0]:.4f}, {kinematic_stds_prelim[3, 1]:.4f}, {kinematic_stds_prelim[3, 2]:.4f}] m")
# =========================================================================================
# -------------------------- KINEMATIC  : One-Step / Batch --------------------------------
# =========================================================================================
print("\n" + "="*60)
print("\n--- Kinematic: Solving using the One-Step / Batch method  ---")

N_total_params_kin = N_params_global_kin + N_params_epoch_kin * num_epochs
total_obs_count = sum(2 * used_sat_in_epoch[j] for j in range(num_epochs) if used_sat_in_epoch[j] > 0)

A_total_kin = np.zeros((total_obs_count, N_total_params_kin))
l_total_kin = np.zeros((total_obs_count, 1))
P_blocks_kin = [p for p in P_list if p is not None]
P_total_kin = block_diag(*P_blocks_kin)

current_row = 0
for j in range(num_epochs):
    if A_kin_list[j] is None:
        continue
    k = used_sat_in_epoch[j]
    num_rows_epoch = 2 * k
    A_j = A_kin_list[j]
    l_j = l_list[j]

    # Place Global part (tropo, ambs)
    A_total_kin[current_row : current_row + num_rows_epoch, :N_params_global_kin] = A_j[:, :N_params_global_kin]
    
    # Place Epoch-specific part (coords_j, clock_j) in its unique block of columns
    start_col_epoch = N_params_global_kin + (j * N_params_epoch_kin)
    end_col_epoch = start_col_epoch + N_params_epoch_kin
    A_total_kin[current_row : current_row + num_rows_epoch, start_col_epoch:end_col_epoch] = A_j[:, N_params_global_kin:]

    l_total_kin[current_row : current_row + num_rows_epoch, :] = l_j
    current_row += num_rows_epoch

N_total_batch_kin = A_total_kin.T @ P_total_kin @ A_total_kin
n_total_batch_kin = A_total_kin.T @ P_total_kin @ l_total_kin
dx_batch_kin = np.linalg.solve(N_total_batch_kin, n_total_batch_kin)
Qxx_bar_batch_kin = np.linalg.inv(N_total_batch_kin)

print("A_total_kin",A_total_kin.shape)
print("n_total_batch_kin",n_total_batch_kin.shape)
print("Qxx_bar_batch_kin", Qxx_bar_batch_kin.shape)

# ------- CORRECTED RESULT EXTRACTION 
print("\nExtracting the time series of positions from the batch solution vector...")
kinematic_positions_batch = []
kinematic_stds_batch = []

for j in range(num_epochs):
    
    start_idx_coords_j = N_params_global_kin + (j * N_params_epoch_kin)
    end_idx_coords_j = start_idx_coords_j + 3
    
    dx_coords_j = dx_batch_kin[start_idx_coords_j:end_idx_coords_j].flatten()
    std_coords_j = np.sqrt(np.diag(Qxx_bar_batch_kin)[start_idx_coords_j:end_idx_coords_j])
    
    final_pos_j = reciever_pos_0 + dx_coords_j
    
    kinematic_positions_batch.append(final_pos_j)
    kinematic_stds_batch.append(std_coords_j)

kinematic_positions_batch = np.array(kinematic_positions_batch)
kinematic_stds_batch = np.array(kinematic_stds_batch)
print("Final estimation positon shape", kinematic_positions_batch.shape)

print("\n--- Kinematic Batch Method Results (Sample) ---")
print("\nPosition for the FIRST epoch:")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_batch[0, 0]:.4f}, {kinematic_positions_batch[0, 1]:.4f}, {kinematic_positions_batch[0, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_batch[0, 0]:.4f}, {kinematic_stds_batch[0, 1]:.4f}, {kinematic_stds_batch[0, 2]:.4f}] m")
print("\nPosition for the 2nd epoch:")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_batch[1, 0]:.4f}, {kinematic_positions_batch[1, 1]:.4f}, {kinematic_positions_batch[1, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_batch[1, 0]:.4f}, {kinematic_stds_batch[1, 1]:.4f}, {kinematic_stds_batch[1, 2]:.4f}] m")
print("\nPosition for the 3rd epoch:")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_batch[2, 0]:.4f}, {kinematic_positions_batch[2, 1]:.4f}, {kinematic_positions_batch[2, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_batch[2, 0]:.4f}, {kinematic_stds_batch[2, 1]:.4f}, {kinematic_stds_batch[2, 2]:.4f}] m")
print("\nPosition for the 4th epoch:")
print(f"  Final Position (X,Y,Z): [{kinematic_positions_batch[3, 0]:.4f}, {kinematic_positions_batch[3, 1]:.4f}, {kinematic_positions_batch[3, 2]:.4f}]")
print(f"  Std Devs (sX,sY,sZ):  [{kinematic_stds_batch[3, 0]:.4f}, {kinematic_stds_batch[3, 1]:.4f}, {kinematic_stds_batch[3, 2]:.4f}] m")

#--------------------------------------------------------------------------
#-------------------Part A 2 : Data quality assessment---------------------
# -------------------------------------------------------------------------
# ------- Satellite Visibility Plot 
print("\n" + "="*60)
print("\n--- Generating Satellite Visibility Plot ---")

# Create a time axis in hours for plotting
time_hours = (time_subset - time_subset[0]) / 3600.

# Prepare the data for eventplot
visibility_data = []
num_epochs, num_sats = code_obs_subset.shape
for s in range(num_sats):
    visible_epochs = np.where(~np.isnan(code_obs_subset[:, s]))[0]
    
    if len(visible_epochs) > 0:
        visible_times = time_hours[visible_epochs].flatten()
        visibility_data.append(visible_times)
    else:
        # If a satellite is never visible, add an empty list
        visibility_data.append([])

# ---------------Plot config
plt.figure(figsize=(14, 8))
prn_y_positions = np.arange(1, num_sats + 1)
plt.eventplot(
    visibility_data,
    colors='red',
    lineoffsets=prn_y_positions,  # Y-position for each satellite  plus one to start from 1 not zero
    linelengths=0.4,                  # Slightly taller lines
    linewidths=2.5,                   # Makes the red lines thicker
    orientation='horizontal'
)
plt.title(f'Satellite Visibility (Starting Epoch: {my_epoch})')
plt.xlabel('GPS time of day [hours]', fontsize=16, fontweight='bold')
plt.ylabel('GPS satellite PRN ', fontsize=16, fontweight='bold')
plt.yticks(np.arange(0, 33, 2), fontsize=14, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold') # Added to modify x-axis ticks
plt.xlim(0, duration_hours)
plt.ylim(-1, num_sats+1)
plt.grid(axis='x', linestyle='-', alpha=0.6)
plt.tight_layout() 
plt.show()
#-----------------------------------------------------
# ------------------ DOP Values Plot -----------------
#-----------------------------------------------------
print("\n" + "="*60)
print("\n--- Generating DOP Values Plot ---")
gdop_list = []
pdop_list = []
hdop_list = []
vdop_list = []
for j in range(num_epochs):
    
    valid_sats_indices = np.where(~np.isnan(code_obs_subset[j, :]))[0]
    k = len(valid_sats_indices)

    # We need at least 4 satellites to solve for position (X,Y,Z) and clock.
    if k < 4:
        gdop_list.append(np.nan); pdop_list.append(np.nan); hdop_list.append(np.nan); vdop_list.append(np.nan)
        continue

    # Get azimuth and elevation for these satellites
    azimuths = sat_azi_subset[j, valid_sats_indices]
    elevations = sat_elev_subset[j, valid_sats_indices]

    # Construct the A_topo matrix (k x 4)
    A_topo = np.zeros((k, 4))
    A_topo[:, 0] = -np.cos(azimuths) * np.cos(elevations)
    A_topo[:, 1] = -np.sin(azimuths) * np.cos(elevations)
    A_topo[:, 2] = -np.sin(elevations)
    A_topo[:, 3] = 1.0
    Q_topo = np.linalg.inv(A_topo.T @ A_topo)
       
    q11, q22, q33, q44 = np.diag(Q_topo)
    if any(q < 0 for q in [q11, q22, q33, q44]):
        gdop_list.append(np.nan); pdop_list.append(np.nan); hdop_list.append(np.nan); vdop_list.append(np.nan)
        continue
    gdop_list.append(np.sqrt(q11 + q22 + q33 + q44))
    pdop_list.append(np.sqrt(q11 + q22 + q33))
    hdop_list.append(np.sqrt(q11 + q22))
    vdop_list.append(np.sqrt(q33))
#-------------plot config

plt.figure(figsize=(12, 6))
plt.plot(time_hours, gdop_list, label='GDOP')
plt.plot(time_hours, pdop_list, label='PDOP')
plt.plot(time_hours, hdop_list, label='HDOP')
plt.plot(time_hours, vdop_list, label='VDOP')
plt.xlabel('Time [hours] into observation window', fontsize=16, fontweight='bold')
plt.ylabel('DOP Value', fontsize=16, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.legend(prop={'size': 14, 'weight': 'bold'})
plt.grid(True)
# plt.ylim(0, 3)
plt.show()
# ==============================================================================
#-------------------------------------------------------------------------------
# ----------------------------------PArt B -------------------------------------
# ==============================================================================

#---------------------------------------------------------------------
# -  coordinates – both static and kinematic – in a 2D scatter plot -
#---------------------------------------------------------------------
print("\n" + "="*60)
print("\n--- kinematic and static result in North, East, Up  ---")

def ecef_to_geodetic(ecef_coords):

    X, Y, Z = ecef_coords
    # WGS84 Elipsoid parameters
    a = 6378137.         # Semi-major axis
    e_sq = 6.69437999014e-3 # Square of first eccentricity

    p = np.sqrt(X**2 + Y**2)
    lon = np.arctan2(Y, X)
    
    # Iterative calculation for latitude
    lat = np.arctan2(Z, p * (1 - e_sq))
    N = a / np.sqrt(1 - e_sq * np.sin(lat)**2)
    h = p / np.cos(lat) - N
    
    for _ in range(5): # Iterate 5 times for convergence
        lat_prev = lat
        N = a / np.sqrt(1 - e_sq * np.sin(lat)**2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(Z, p * (1 - e_sq * N / (N + h)))
        if abs(lat - lat_prev) < 1e-12:
            break         
    return lat, lon
# ----------Convert your a-priori coordinates to latitude and longitude
lat_rad, lon_rad = ecef_to_geodetic(reciever_pos_0)
print(f"A-priori geodetic coordinates: Latitude={np.rad2deg(lat_rad):.6f}°, Longitude={np.rad2deg(lon_rad):.6f}°")
# ----------Build the rotation matrix R
phi = lat_rad
lamb = lon_rad
R = np.array([
    [-np.sin(phi) * np.cos(lamb), -np.sin(phi) * np.sin(lamb),  np.cos(phi)],
    [-np.sin(lamb)              ,  np.cos(lamb)              ,  0            ],
    [ np.cos(phi) * np.cos(lamb),  np.cos(phi) * np.sin(lamb),  np.sin(phi)]
])
dx_static_ecef = final_pos_static_batch - reciever_pos_0  # Calculate the difference vector for the STATIC solution
dNEU_static = R @ dx_static_ecef  #Transform the static difference vector to North, East, Up

#----------Transform all kinematic difference vectors to North, East, Up
dx_kinematic_ecef = kinematic_positions_prelim - reciever_pos_0
dNEU_kinematic = (R @ dx_kinematic_ecef.T).T
#----------Create the scatter plot
fig, ax = plt.subplots(figsize=(10, 10))

# 2. Plot your data using the 'ax' object
ax.scatter(
    dNEU_kinematic[:, 1], # East component
    dNEU_kinematic[:, 0], # North component
    label='Kinematic',
    marker='.',
    color='black',
    alpha=0.7
)
ax.scatter(
    dNEU_static[1], # East
    dNEU_static[0], # North
    label='Static',
    marker='x',
    color='red',
    s=200,
    linewidth=3
)
# ---Set labels and styles using the 'ax' object
ax.set_xlabel('East [m]', fontsize=16, fontweight='bold')
ax.set_ylabel('North [m]', fontsize=16, fontweight='bold')
ax.tick_params(axis='both', which='major', labelsize=14) # Styles ticks
ax.legend(prop={'size': 14, 'weight': 'bold'})
ax.grid(True)
axis_limit = 0.025 
ax.set_xlim(-axis_limit, axis_limit)
ax.set_ylim(-axis_limit, axis_limit)
ax.set_aspect('equal', adjustable='box')
plt.show()
#-------------------------------------------------------------------------
#--- kinematic topocentric coordinate components as a function of time----
#-------------------------------------------------------------------------
# ----------Create the time series plot
plt.figure(figsize=(14, 7))
plt.plot(time_hours, dNEU_kinematic[:, 0], label='North', linewidth=1)
plt.plot(time_hours, dNEU_kinematic[:, 1], label='East', linewidth=1)
plt.plot(time_hours, dNEU_kinematic[:, 2], label='Up', linewidth=1)
print(dNEU_kinematic)
plt.title('Kinematic Topocentric Coordinates Over Time', fontsize=20, fontweight='bold')
plt.xlabel('GPS time of day [hours]', fontsize=16, fontweight='bold')
plt.ylabel('Topocentric coordinate [m]', fontsize=16, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.legend(prop={'size': 14, 'weight': 'bold'})
plt.grid(True)
plt.tight_layout()
plt.show()

# -----Calculate and print statistics for each component
north_comp = dNEU_kinematic[:, 0]
east_comp = dNEU_kinematic[:, 1]
up_comp = dNEU_kinematic[:, 2]
# -----North
mean_n = np.nanmean(north_comp)
std_n = np.nanstd(north_comp)
rms_n = np.sqrt(np.nanmean(north_comp**2))
# ----East
mean_e = np.nanmean(east_comp)
std_e = np.nanstd(east_comp)
rms_e = np.sqrt(np.nanmean(east_comp**2))
# -----Up 
mean_u = np.nanmean(up_comp)
std_u = np.nanstd(up_comp)
rms_u = np.sqrt(np.nanmean(up_comp**2))

print("\n--- Kinematic Solution Statistics (in meters) ---")
print(f"Component |   Mean   | Std. Dev. |    RMS")
print("-" * 45)
print(f"North     | {mean_n:8.4f} | {std_n:9.4f} | {rms_n:8.4f}")
print(f"East      | {mean_e:8.4f} | {std_e:9.4f} | {rms_e:8.4f}")
print(f"Up        | {mean_u:8.4f} | {std_u:9.4f} | {rms_u:8.4f}")

#------------------------------------------------------------------
#---------------Topocentriic standard Deviation---------------------
#------------------------------------------------------------------
stds_topo_kin = []
time_hours = (time_subset - time_subset[0]) / 3600.0

for Q_ee_j in Q_ee_kin_list:
    if Q_ee_j is None:
        stds_topo_kin.append([np.nan, np.nan, np.nan])
        continue
    
    # -------Extract the 3x3 ECEF coordinate part from the epoch cofactor matrix
    Q_ecef_coords_j = Q_ee_j[:3, :3]
    # -------Applying the law of variance propagation: Q_topo = R * Q_ECEF * R**T
    Q_topo_j = R @ Q_ecef_coords_j @ R.T
    # -------The diagonal elements are the variances.
    variances_topo = np.diag(Q_topo_j).copy()
    # --------Handle potential negative variances from numerical instability
    variances_topo[variances_topo < 0] = np.nan 
    # --------Take the square root to get standard deviations
    stds_j = np.sqrt(variances_topo)
    stds_topo_kin.append(stds_j)
stds_topo_kin = np.array(stds_topo_kin)

plt.figure(figsize=(14, 7))
plt.plot(time_hours, stds_topo_kin[:, 0] * 1000, label='North STD')  # Multiply by 1000 to convert from meters to millimeters (mm)
plt.plot(time_hours, stds_topo_kin[:, 1] * 1000, label='East STD')
plt.plot(time_hours, stds_topo_kin[:, 2] * 1000, label='Up STD')
plt.xlabel('GPS time of day [hours]', fontsize=16, fontweight='bold')
plt.ylabel('Topocentric STD [mm]', fontsize=16, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.legend(prop={'size': 14, 'weight': 'bold'})
plt.title('Formal Standard Deviations of Kinematic Coordinates',fontsize=16, fontweight='bold') # This remains commented
plt.grid(True)
plt.ylim(bottom=0)           #  y-axis starts at 0
plt.tight_layout() # Recommended to prevent labels from being cut off
plt.show()
#-------------------------------------------------------------
# ---------------- Linear Detrending Function --------------
#-------------------------------------------------------------

# ------Create a time axis in hours  IT S 1D
time_hours = ((time_subset - time_subset[0]) / 3600.0).flatten()

def detrend(data, time_axis):
    #Removing the best-fit linear trend from data. 
    
    data_1d = data.flatten()
    time_1d = time_axis.flatten()
    valid_indices = ~np.isnan(data_1d)

    # Fit a 1st-degree polynomial (a line) to the valid data
    p = np.polyfit(time_1d[valid_indices], data_1d[valid_indices], 1)

    # Evaluate the trend line at all time points
    trend = np.polyval(p, time_1d)
    # Subtract the trend and return in the original data shape
    return (data_1d - trend).reshape(data.shape)

#----------Detrend both clock error time series
detrended_static_clock = detrend(static_clock_errors, time_hours)
detrended_kinematic_clock = detrend(kinematic_clock_errors, time_hours)
plt.figure(figsize=(14, 7))
plt.plot(time_hours, detrended_static_clock, label='Static', color='black', linewidth=2.5)
plt.plot(time_hours, detrended_kinematic_clock, label='Kinematic', color='red', linewidth=1.5)
plt.xlabel('GPS time of day [hours]', fontsize=16, fontweight='bold')
plt.ylabel('Linearly detrended rec. clock error [m]', fontsize=16, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.legend(prop={'size': 14, 'weight': 'bold'})
plt.title('Linearly Detrended Receiver Clock Error', fontsize=16, fontweight='bold') 
plt.grid(True)
plt.tight_layout() 
plt.show()

#----------------------------------------------------------------------
#-----------Tropospheric Zenith Path Delay (ZPD) plot------------------
#----------------------------------------------------------------------

#--------Extract the ZPD values from the solution vectors
# Static: ZPDs are after the 3 coordinate parameters
zpd_static = dx_g_static[3:7].flatten() 
# Kinematic: ZPDs are the first 4 parameters
zpd_kinematic = dx_g_kin[0:4].flatten()


time_steps = [0, 1, 2, 3, 4] # The edges of the hour blocks
zpd_static_steps = np.append(zpd_static, zpd_static[-1])
zpd_kinematic_steps = np.append(zpd_kinematic, zpd_kinematic[-1])

# Convert to millimeters
zpd_static_mm = zpd_static * 1000
zpd_kinematic_mm = zpd_kinematic * 1000

plt.figure(figsize=(14, 7))
# --- Plot only horizontal lines manually ---
for i in range(len(time_steps)):
    if i < len(time_steps) - 1:
        plt.hlines(zpd_static_mm[i], time_steps[i], time_steps[i+1], 
                   colors='tab:blue', linewidth=3, label='Static' if i == 0 else "")
        plt.hlines(zpd_kinematic_mm[i], time_steps[i], time_steps[i+1], 
                   colors='tab:orange', linewidth=3, label='Kinematic' if i == 0 else "")

plt.title('Tropospheric Zenith Path Delay (ZPD)', fontsize=16, fontweight='bold')
plt.xlabel('GPS time of day [hours]', fontsize=14, fontweight='bold')
plt.ylabel('Tropospheric ZPD [mm]', fontsize=14, fontweight='bold')
plt.xticks(np.arange(0, 4.5, 0.5), fontsize=12, fontweight='bold')
plt.yticks(fontsize=12, fontweight='bold')
plt.grid(True, linewidth=0.8)
plt.legend(fontsize=12, loc='upper left', frameon=False)
plt.show()

#--------------------------------------------------------------------
#--------------Task 3c: Carrier Phase Ambiguities Plot--------------
#--------------------------------------------------------------------
#-----Extract the ambiguity values
amb_static = dx_g_static[7:].flatten()

# Kinematic: Ambs are after 4 tropo params
amb_kinematic = dx_g_kin[4:].flatten()

# Check for length consistency 
min_amb_len = min(len(amb_static), len(amb_kinematic))

# -------Get the satellite PRN indices for labeling the x-axis
# Filter sat_to_amb_map to only include PRNs for which we have ambiguity data
# This step sorts the *internal 0-indexed satellite IDs* based on their ambiguity array index.
sorted_internal_sat_ids = sorted(
    [sat_id for sat_id, amb_idx in sat_to_amb_map.items() if amb_idx < min_amb_len],
    key=lambda sat_id: sat_to_amb_map[sat_id]
)

# Now, crucially, we add 1 to these internal IDs to get the display PRN numbers
prn_labels = [str(sat_id + 1) for sat_id in sorted_internal_sat_ids]


x = np.arange(1, len(prn_labels) + 1)
width = 0.35 # the width of the bars

fig, ax = plt.subplots(figsize=(14, 8))

min_height_display = 0.5    # Define a minimum display height for very small bars to make them visible
# Apply min_height_display for static
amb_static_display = np.copy(amb_static)
small_static_indices = (np.abs(amb_static_display) < min_height_display) & (amb_static_display != 0)
amb_static_display[small_static_indices] = np.sign(amb_static_display[small_static_indices]) * min_height_display
amb_static_display[amb_static_display == 0] = min_height_display # Display 0 as a small bar for visibility

amb_kinematic_display = np.copy(amb_kinematic)
small_kinematic_indices = (np.abs(amb_kinematic_display) < min_height_display) & (amb_kinematic_display != 0)
amb_kinematic_display[small_kinematic_indices] = np.sign(amb_kinematic_display[small_kinematic_indices]) * min_height_display
amb_kinematic_display[amb_kinematic_display == 0] = min_height_display # Display 0 as a small bar for visibility

rects1 = ax.bar(x - width/2, amb_static_display, width, label='Static', color='darkblue')
rects2 = ax.bar(x + width/2, amb_kinematic_display, width, label='Kinematic', color='darkorange')
ax.set_ylabel('Ionosphere-free carrier phase ambiguities [m]', fontsize=16, fontweight='bold')
ax.set_xlabel('PRN', fontsize=16, fontweight='bold')
# ax.set_title('Estimated Float Carrier Phase Ambiguities', fontsize=18, fontweight='bold')
ax.set_xticks(x) # Set tick locations at 1, 2, 3...
ax.set_xticklabels(prn_labels, fontsize=16, fontweight='bold') # Assign PRN labels ('1', '2', '3'...) to those locations
ax.set_xlim(x[0] - width, x[-1] + width)
ax.tick_params(axis='y', labelsize=16) # Y-axis tick labels
ax.legend(fontsize=16)
ax.grid(axis='y', linestyle='--')
fig.tight_layout()
plt.show()

#-------------------------------------------------------------------
#-------------------- Task 4  Observation Residuals ----------------
#-------------------------------------------------------------------

# -----------Calculate Residuals and Store Raw Data 

# ----- Static Residuals 
static_residuals_data_raw = {'code': [], 'phase': [], 'elev_deg': [], 'sat_id': []}

for j in range(num_epochs):
    if A_list[j] is None: continue
    A_j, l_j, k = A_list[j], l_list[j], used_sat_in_epoch[j]
    clock_error_j = static_clock_errors[j]
    dx_j = np.vstack([dx_g_static, [[clock_error_j]]])
    v_j = A_j @ dx_j - l_j
    
    valid_sats_indices = np.where(~np.isnan(code_obs_subset[j, :]))[0]
    elev_j = sat_elev_subset[j, valid_sats_indices]
    
    static_residuals_data_raw['code'].extend(v_j[:k].flatten())
    static_residuals_data_raw['phase'].extend(v_j[k:].flatten())
    static_residuals_data_raw['elev_deg'].extend(np.rad2deg(elev_j.flatten()))
    static_residuals_data_raw['sat_id'].extend(valid_sats_indices)

# ----- Kinematic Residuals 
kinematic_residuals_data_raw = {'code': [], 'phase': [], 'elev_deg': [], 'sat_id': []}
for j in range(num_epochs):
    if A_kin_list[j] is None: continue
    A_j, l_j, k = A_kin_list[j], l_list[j], used_sat_in_epoch[j]    
    N_ge_j, N_ee_j, n_e_j = N_ge_kin_list[j], N_ee_kin_list[j], n_e_kin_list[j]
    N_ee_inv_j = np.linalg.inv(N_ee_j)
    dx_e_j = N_ee_inv_j @ (n_e_j - (N_ge_j.T @ dx_g_kin))    
    dx_j = np.vstack([dx_g_kin, dx_e_j])
    v_j = A_j @ dx_j - l_j
    
    valid_sats_indices = np.where(~np.isnan(code_obs_subset[j, :]))[0]
    elev_j = sat_elev_subset[j, valid_sats_indices]
    
    kinematic_residuals_data_raw['code'].extend(v_j[:k].flatten())
    kinematic_residuals_data_raw['phase'].extend(v_j[k:].flatten())
    kinematic_residuals_data_raw['elev_deg'].extend(np.rad2deg(elev_j.flatten()))
    kinematic_residuals_data_raw['sat_id'].extend(valid_sats_indices)

# ------ Reorganizing Data into a Per-Satellite Structure 
print("--- Reorganizing data by satellite for plotting ---")

# Static Data
static_data_by_sat = {}
for i in range(len(static_residuals_data_raw['sat_id'])):
    sat_id = static_residuals_data_raw['sat_id'][i]
    if sat_id not in static_data_by_sat:
        static_data_by_sat[sat_id] = {'elev_deg': [], 'code': [], 'phase': []}
    static_data_by_sat[sat_id]['elev_deg'].append(static_residuals_data_raw['elev_deg'][i])
    static_data_by_sat[sat_id]['code'].append(static_residuals_data_raw['code'][i])
    static_data_by_sat[sat_id]['phase'].append(static_residuals_data_raw['phase'][i])

# Kinematic Data
kinematic_data_by_sat = {}
for i in range(len(kinematic_residuals_data_raw['sat_id'])):
    sat_id = kinematic_residuals_data_raw['sat_id'][i]
    if sat_id not in kinematic_data_by_sat:
        kinematic_data_by_sat[sat_id] = {'elev_deg': [], 'code': [], 'phase': []}
    kinematic_data_by_sat[sat_id]['elev_deg'].append(kinematic_residuals_data_raw['elev_deg'][i])
    kinematic_data_by_sat[sat_id]['code'].append(kinematic_residuals_data_raw['code'][i])
    kinematic_data_by_sat[sat_id]['phase'].append(kinematic_residuals_data_raw['phase'][i])

# -------Creating the Final Plot with Continuous Lines 
fig, axs = plt.subplots(2, 2, figsize=(18, 14), sharex=True)
fig.suptitle('Observation Residuals vs. Elevation Angle', fontsize=16)
cmap = plt.get_cmap('viridis', 32)

# -------Plot Static Data
for sat_id, data in static_data_by_sat.items():
    elevs = np.array(data['elev_deg'])
    sort_indices = np.argsort(elevs)
    color = cmap(sat_id / 31.0)
    axs[0, 0].plot(elevs[sort_indices], np.array(data['code'])[sort_indices], color=color, linewidth=0.7)
    axs[1, 0].plot(elevs[sort_indices], np.array(data['phase'])[sort_indices], color=color, linewidth=0.7)

# ------Plot Kinematic Data
for sat_id, data in kinematic_data_by_sat.items():
    elevs = np.array(data['elev_deg'])
    sort_indices = np.argsort(elevs)
    color = cmap(sat_id / 31.0)
    axs[0, 1].plot(elevs[sort_indices], np.array(data['code'])[sort_indices], color=color, linewidth=0.7)
    axs[1, 1].plot(elevs[sort_indices], np.array(data['phase'])[sort_indices], color=color, linewidth=0.7)

axs[0, 0].set_title('Static'); axs[0, 0].set_ylabel('Code residuals [m]'); axs[0, 0].set_ylim(-8, 8); axs[0, 0].grid(True)
axs[0, 1].set_title('Kinematic'); axs[0, 1].set_ylabel('Code residuals [m]'); axs[0, 1].set_ylim(-8, 8); axs[0, 1].grid(True)
axs[1, 0].set_xlabel('Elevation angle [deg]'); axs[1, 0].set_ylabel('Carrier phase residuals [m]'); axs[1, 0].set_ylim(-0.05, 0.05); axs[1, 0].grid(True)
axs[1, 1].set_xlabel('Elevation angle [deg]'); axs[1, 1].set_ylabel('Carrier phase residuals [m]'); axs[1, 1].set_ylim(-0.05, 0.05); axs[1, 1].grid(True)
plt.xlim(0, 90)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

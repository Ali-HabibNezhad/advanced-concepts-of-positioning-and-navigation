#-----------------------------------------Name: ALI HABIB NEZHAD---------------------------------#
# -----------------------------Exercise: Precise Point Positioning ------------------------------#
#--------------------------------------Date: 27. Oct 2025------------------------------------------#

import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from scipy.stats import chi2

# -----------------------------
# Constants (GPS)
# -----------------------------
C = 299792458.0
F1 = 1575.42e6
F2 = 1227.60e6
LAMBDA1 = C / F1
LAMBDA2 = C / F2

data = scipy.io.loadmat(r"D:\1- COURSE\1- Second WISE2025\2- Advanced Concepts for Positioning and Navigation (Schön)\LAB\Exercise_3_Ambiguity_Resolution_and_Integrity\ACPN_AR_Integrity_data.mat")

if "OBS" not in data:
    raise KeyError(f"'OBS' not found. Keys: {list(data.keys())}")

OBS = data["OBS"].astype(float)   # (2880, 36, 4)
print("OBS shape:", OBS.shape)


#----------------------------------------------------------------------------------------
#                Task 1.1: Melbourne-Wübbena for 6 representative satellites
#--------------------------------------Task 1.1------------------------------------------
# Assumption used in this lab dataset: [P1, P2, L1, L2]
P1 = OBS[..., 0]
P2 = OBS[..., 1]
L1_raw = OBS[..., 2]
L2_raw = OBS[..., 3]

# -----------------------------
# Robust detection: phase cycles vs meters
# -----------------------------
mP = np.nanmedian(np.abs(P1[np.isfinite(P1)]))
mL = np.nanmedian(np.abs(L1_raw[np.isfinite(L1_raw)]))

# Compare two hypotheses: L is meters vs L is cycles
err_meters = abs(np.log((mL + 1e-12) / (mP + 1e-12)))
err_cycles = abs(np.log((mL * LAMBDA1 + 1e-12) / (mP + 1e-12)))

phase_looks_like_cycles = err_cycles < err_meters
print("phase_looks_like_cycles =", phase_looks_like_cycles)

if phase_looks_like_cycles:
    L1 = L1_raw * LAMBDA1
    L2 = L2_raw * LAMBDA2
else:
    L1, L2 = L1_raw, L2_raw

# -----------------------------
# Task 1.1: Melbourne-Wübbena
# W = LW - PN
# LW = f1/(f1-f2)*L1 - f2/(f1-f2)*L2
# PN = f1/(f1+f2)*P1 + f2/(f1+f2)*P2
# -----------------------------
LW = (F1/(F1 - F2))*L1 - (F2/(F1 - F2))*L2
PN = (F1/(F1 + F2))*P1 + (F2/(F1 + F2))*P2
W = LW - PN  # (epochs, sats)

# -----------------------------
# Pick 6 representative satellites (most finite samples)
# -----------------------------
valid_counts = np.sum(np.isfinite(W), axis=0)
sat_idx_6 = list(np.argsort(valid_counts)[-6:][::-1])
print("Selected 6 satellite indices:", sat_idx_6)
print("Valid epochs for them:", valid_counts[sat_idx_6])

# -----------------------------
# Plot
# -----------------------------
dt = 30.0  # seconds per epoch (2880 epochs = 24 h)
t_hours = (np.arange(W.shape[0]) * dt) / 3600.0

plt.figure(figsize=(12, 6))

for s in sat_idx_6:
    plt.plot(t_hours, W[:, s], label=f"PRN {s+1}")

plt.xlabel("Time [hours]", fontweight="bold", fontstyle="italic")
plt.ylabel("Melbourne–Wübbena W [m]", fontweight="bold", fontstyle="italic")
plt.xticks(plt.xticks()[0], plt.xticks()[1], fontweight="bold", fontstyle="italic")
plt.yticks(plt.yticks()[0], plt.yticks()[1], fontweight="bold", fontstyle="italic")
plt.title(
    "Task 1.1: Melbourne–Wübbena combination (6 representative satellites)",
    fontweight="bold",
    fontstyle="italic"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

#----------------------------------------------------------------------------------------
#                       Task 1.2: Task 1.2 Properties of linear combinations
#--------------------------------------Task 1.2------------------------------------------
def lc_terms(alpha, beta):
    # lambda12 = 1 / (alpha/lambda1 + beta/lambda2)
    denom = (alpha / LAMBDA1) + (beta / LAMBDA2)
    if denom == 0:
        return np.nan, np.nan, np.nan, np.nan

    lam12 = 1.0 / denom
    k1 = alpha * lam12 / LAMBDA1
    k2 = beta  * lam12 / LAMBDA2

    # I2 = (f1/f2)^2 * I1, normalized on I1
    iono_factor = k1 + k2 * (F1/F2)**2
    return k1, k2, iono_factor, lam12

a_min, a_max = -100, 100
b_min, b_max = -100, 100
alphas = np.arange(a_min, a_max+1)
betas  = np.arange(b_min, b_max+1)

I = np.full((betas.size, alphas.size), np.nan)
Lam = np.full((betas.size, alphas.size), np.nan)

for i, b in enumerate(betas):
    for j, a in enumerate(alphas):
        k1, k2, iono_factor, lam12 = lc_terms(a, b)
        I[i, j] = iono_factor
        Lam[i, j] = lam12

# (optional, matches the “avoid negative” hint): keep only positive
# I_masked = np.where(I > 0, I, np.nan)
I_masked = np.abs(I)

Lam_masked = np.where(Lam > 0, Lam, np.nan)           # phisically meaningless minus

extent = [alphas[0], alphas[-1], betas[0], betas[-1]]

vals = I_masked[np.isfinite(I_masked)]
vmin, vmax = np.percentile(vals, [2, 87])   # adjust if needed

plt.figure(figsize=(10,7))
im = plt.imshow(I_masked, origin="lower", extent=extent, aspect="auto",
                vmin=vmin, vmax=vmax)
plt.colorbar(im, label="Ionosphere factor I1,2 / I1 [-]")
plt.xlabel("alpha [-]", fontweight="bold", fontstyle="italic")
plt.ylabel("beta [-]", fontweight="bold", fontstyle="italic")
plt.xticks(plt.xticks()[0], plt.xticks()[1], fontweight="bold",fontstyle="italic")
plt.yticks(plt.yticks()[0],plt.yticks()[1],fontweight="bold",fontstyle="italic")
plt.title("Task 1.2: Ionospheric term over alpha/beta (clipped)", fontweight="bold", fontstyle="italic")
plt.tight_layout()
plt.show()


vals = I_masked[np.isfinite(I_masked)]
vmin, vmax = np.percentile(vals, [0.005, 0.1])   # adjust if needed
plt.figure(figsize=(10,7))
im = plt.imshow(Lam_masked, origin="lower", extent=extent, aspect="auto",
                vmin=vmin, vmax=vmax)
plt.colorbar(im, label="Wavelength lambda1,2 [m]")
plt.xlabel("alpha [-]", fontweight="bold", fontstyle="italic")
plt.ylabel("beta [-]", fontweight="bold", fontstyle="italic")
plt.xticks(plt.xticks()[0], plt.xticks()[1], fontweight="bold",fontstyle="italic")
plt.yticks(plt.yticks()[0],plt.yticks()[1],fontweight="bold",fontstyle="italic")
plt.title("Task 1.2: Wavelength lambda1,2 (clipped)", fontweight="bold", fontstyle="italic")
plt.tight_layout()
plt.show()

# Suggest alpha,beta with minimal |iono_factor| under positivity mask
absI = np.abs(I_masked)
idx = np.nanargmin(absI)
ib, ia = np.unravel_index(idx, absI.shape)
a_best, b_best = alphas[ia], betas[ib]
print("Suggested (alpha,beta):", (a_best, b_best))
print("Iono factor:", I_masked[ib, ia], "lambda12 [m]:", Lam_masked[ib, ia])

#----------------------------------------------------------------------------------------
#            Task 2: ambiguity resolution (ellipse, rectangle, Ω, ratio test, plots)
#--------------------------------------Task 2------------------------------------------ 

# Given by the exercise
N_hat = np.array([5.3, 3.4], dtype=float)

Q_NN = np.array([[2.52, 2.73],
                 [2.73, 4.01]], dtype=float)

Q_Nx = np.array([[7.5, 16.5, 25.5],
                 [12.0, 9.5, 20.5]], dtype=float)   # [mm]

Q_xx = np.array([[200, 150, 50],
                 [150, 250, 75],
                 [50, 75, 400]], dtype=float)        # [mm^2]

chi2_val = chi2.ppf(0.99, df=2)   # you can change confidence if the sheet uses another one
print("chi^2 (df=2, 99%):", chi2_val)

def ellipse_points(N_hat, Q_NN, chi2_val, n_points=500):
    w, V = np.linalg.eigh(Q_NN)
    a = np.sqrt(chi2_val * w[0])
    b = np.sqrt(chi2_val * w[1])
    th = np.linspace(0, 2*np.pi, n_points)
    circle = np.vstack([a*np.cos(th), b*np.sin(th)])
    E = (V @ circle).T + N_hat
    return E

def candidates_in_ellipse(N_hat, Q_NN, chi2_val):
    Qinv = np.linalg.inv(Q_NN)
    E = ellipse_points(N_hat, Q_NN, chi2_val, n_points=720)
    mins = np.floor(E.min(axis=0)).astype(int)
    maxs = np.ceil(E.max(axis=0)).astype(int)

    cand = []
    for n1 in range(mins[0], maxs[0]+1):
        for n2 in range(mins[1], maxs[1]+1):
            d = np.array([n1, n2], float) - N_hat
            Omega = float(d.T @ Qinv @ d)
            if Omega <= chi2_val + 1e-12:
                cand.append((n1, n2, Omega))
    return cand

def ambiguity_fix_rounding(N_hat, Q_NN, Q_Nx, Q_xx):
    N_check = np.round(N_hat).astype(int)
    Qinv = np.linalg.inv(Q_NN)
    dN = (N_check - N_hat).reshape(2,1)
    dx = - (Q_Nx.T @ Qinv @ dN).reshape(3)  # [mm]
    Q_x_fixed = Q_xx - (Q_Nx.T @ Qinv @ Q_Nx)
    return N_check, dx, Q_x_fixed

def fara_sigma_rectangle_candidates(N_hat, Q_NN, chi2_val):
    sig = np.sqrt(np.diag(Q_NN))
    hw = np.sqrt(chi2_val) * sig
    lo = np.ceil(N_hat - hw).astype(int)
    hi = np.floor(N_hat + hw).astype(int)

    Qinv = np.linalg.inv(Q_NN)
    cand = []
    for n1 in range(lo[0], hi[0]+1):
        for n2 in range(lo[1], hi[1]+1):
            d = np.array([n1, n2], float) - N_hat
            Omega = float(d.T @ Qinv @ d)
            # FARA compatibility test: keep only if inside ellipsoid
            if Omega <= chi2_val + 1e-12:
                cand.append((n1, n2, Omega))

    cand.sort(key=lambda x: x[2])
    best = cand[0]
    second = cand[1] if len(cand) > 1 else None
    ratio = (second[2] / best[2]) if (second and best[2] > 0) else np.inf
    return cand, best, second, ratio, (lo, hi)

ellipse_cands = candidates_in_ellipse(N_hat, Q_NN, chi2_val)
print("Integer candidates inside ellipse:", len(ellipse_cands))

N_check, dx, Q_x_fixed = ambiguity_fix_rounding(N_hat, Q_NN, Q_Nx, Q_xx)
print("Rounding N_check:", N_check)
print("dx = x_fixed - x_hat [mm]:", dx)
print("Q_x_fixed [mm^2]:\n", Q_x_fixed)

rect_cands, best, second, ratio, rect = fara_sigma_rectangle_candidates(N_hat, Q_NN, chi2_val)
print("Rectangle bounds lo/hi:", rect)
print("Best candidate:", best)
print("Second best:", second)
print("Ratio Ω2/Ω1:", ratio)

#---------------------
#       plots
#-------------------- 
# Plot ellipse + rectangle + candidates and Ω
E = ellipse_points(N_hat, Q_NN, chi2_val)

lo, hi = rect
R = np.array([[c[0], c[1]] for c in rect_cands], float)
Om = np.array([c[2] for c in rect_cands], float)
Epts = np.array([[c[0], c[1]] for c in ellipse_cands], float) if ellipse_cands else np.empty((0,2))

# ---- all integer candidates inside rectangle (Sigma search space)
N1_grid = np.arange(lo[0], hi[0] + 1)
N2_grid = np.arange(lo[1], hi[1] + 1)
N1_rect, N2_rect = np.meshgrid(N1_grid, N2_grid)
N_rect_all = np.column_stack([N1_rect.ravel(), N2_rect.ravel()])

plt.figure(figsize=(10,8))

# rectangle border
plt.plot(
    [lo[0], hi[0], hi[0], lo[0], lo[0]],
    [lo[1], lo[1], hi[1], hi[1], lo[1]],
    linewidth=2,
    label="Rectangle search space"
)

# ellipse border
plt.plot(E[:,0], E[:,1], linewidth=2, label="Elliptical search space")

# ---- plot ALL rectangle integer points (no label)
plt.scatter(
    N_rect_all[:, 0],
    N_rect_all[:, 1],
    s=20,
    color="gray"
)

# rectangle candidates colored by Ω (FARA-compatible)
sc = plt.scatter(R[:,0], R[:,1], c=Om, s=45)
cbar = plt.colorbar(sc)
cbar.set_label("Selection criterion Ω [-]")

# colorbar ticks (manual)
cbar.ax.set_yticks(cbar.ax.get_yticks())
cbar.ax.set_yticklabels(
    cbar.ax.get_yticklabels(),
    fontweight="bold",
    fontstyle="italic"
)

# candidates inside ellipse (outline)
if Epts.shape[0] > 0:
    plt.scatter(
        Epts[:,0], Epts[:,1],
        facecolors="none",
        edgecolors="k",
        s=90,
        label="Integer candidates inside ellipse"
    )

# float solution
plt.scatter(
    [N_hat[0]], [N_hat[1]],
    marker="x",
    s=140,
    label="Float solution N_hat"
)

# best / second best
plt.scatter(
    [best[0]], [best[1]],
    marker="*",
    s=260,
    label=f"Best (Ω={best[2]:.4g})"
)

if second is not None:
    plt.scatter(
        [second[0]], [second[1]],
        marker="P",
        s=180,
        label=f"2nd best (Ω={second[2]:.4g})"
    )

# axis labels
plt.xlabel("N1 [-]", fontweight="bold", fontstyle="italic")
plt.ylabel("N2 [-]", fontweight="bold", fontstyle="italic")

# title
plt.title(
    f"Task 2: Search spaces and candidates (ratio Ω2/Ω1 = {ratio:.3g})",
    fontweight="bold",
    fontstyle="italic"
)

# ticks
plt.xticks(
    plt.xticks()[0],
    plt.xticks()[1],
    fontweight="bold",
    fontstyle="italic"
)
plt.yticks(
    plt.yticks()[0],
    plt.yticks()[1],
    fontweight="bold",
    fontstyle="italic"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

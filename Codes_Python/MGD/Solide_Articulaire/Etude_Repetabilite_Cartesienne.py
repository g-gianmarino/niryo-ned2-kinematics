# %% [1] MODÈLE ALGÉBRIQUE DU MGD (Base identique à Calcul_Solide_x_Articulaire.py)
import itertools
import math
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Variables symboliques
J1, J2, J3, J4, J5, J6 = sp.symbols('J1 J2 J3 J4 J5 J6')

# Longueurs géométriques fixes du Niryo Ned2 (en mm)
L0  = 101.3
L1  = 65.0
L2x = 12.0
L2  = 221.0
L3x = 32.5
L3  = 65.0
L4  = 170.0
L5x = 9.25
L5  = 19.7
L6  = 113.5

T0_1 = sp.Matrix([
    [sp.cos(J1), -sp.sin(J1),  0, 0],
    [sp.sin(J1),  sp.cos(J1),  0, 0],
    [0,           0,           1, L0],
    [0,           0,           0, 1]
])

T1_2 = sp.Matrix([
    [sp.cos(J2), -sp.sin(J2),  0, 0],
    [0,           0,          -1, 0],
    [sp.sin(J2),  sp.cos(J2),  0, L1],
    [0,           0,           0, 1]
])

T2_3 = sp.Matrix([
    [-sp.sin(J3), -sp.cos(J3),  0, L2x],
    [ sp.cos(J3), -sp.sin(J3),  0, L2],
    [ 0,           0,           1, 0],
    [ 0,           0,           0, 1]
])

T3_4 = sp.Matrix([
    [sp.cos(J4), -sp.sin(J4),  0,  L3x],
    [0,           0,          -1, -L3],
    [sp.sin(J4),  sp.cos(J4),  0,  0],
    [0,           0,           0,  1]
])

T4_5 = sp.Matrix([
    [ sp.cos(J5), -sp.sin(J5), 0, 0],
    [ 0,           0,          1, 0],
    [-sp.sin(J5), -sp.cos(J5), 0, L4],
    [ 0,           0,          0, 1]
])

T5_6 = sp.Matrix([
    [sp.cos(J6), -sp.sin(J6),  0,  L5x],
    [0,           0,          -1, -L5],
    [sp.sin(J6),  sp.cos(J6),  0,  0],
    [0,           0,           0,  1]
])

T6_Ep = sp.Matrix([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, L6],
    [0, 0, 0, 1]
])

TEp_E = sp.Matrix([
    [0,  0, 1, 0],
    [0, -1, 0, 0],
    [1,  0, 0, 0],
    [0,  0, 0, 1]
])

T6_E = T6_Ep * TEp_E

# Multiplication globale de la chaîne cinématique
T0_E = T0_1 * T1_2 * T2_3 * T3_4 * T4_5 * T5_6 * T6_E

# Fonctions numériques rapides compilées à partir de T0_E
calc_Px = sp.lambdify((J1, J2, J3, J4, J5, J6), T0_E[0, 3], "math")
calc_Py = sp.lambdify((J1, J2, J3, J4, J5, J6), T0_E[1, 3], "math")
calc_Pz = sp.lambdify((J1, J2, J3, J4, J5, J6), T0_E[2, 3], "math")
calc_R  = sp.lambdify((J1, J2, J3, J4, J5, J6), T0_E[:3, :3], "numpy")


def calculer_pose_mgd(angles_deg):
    """Calcule (Px, Py, Pz) en mm et (Roll, Pitch, Yaw) en degrés à partir des 6 angles en degrés."""
    j1_r, j2_r, j3_r, j4_r, j5_r, j6_r = [math.radians(a) for a in angles_deg]

    px = float(calc_Px(j1_r, j2_r, j3_r, j4_r, j5_r, j6_r))
    py = float(calc_Py(j1_r, j2_r, j3_r, j4_r, j5_r, j6_r))
    pz = float(calc_Pz(j1_r, j2_r, j3_r, j4_r, j5_r, j6_r))

    r_mat = calc_R(j1_r, j2_r, j3_r, j4_r, j5_r, j6_r)
    r11, r12 = float(r_mat[0, 0]), float(r_mat[0, 1])
    r21, r22 = float(r_mat[1, 0]), float(r_mat[1, 1])
    r31, r32, r33 = float(r_mat[2, 0]), float(r_mat[2, 1]), float(r_mat[2, 2])

    # Calcul des angles Roll-Pitch-Yaw (identique à Calcul_Solide_x_Articulaire.py)
    if r11 == 0 and r21 == 0:
        beta_rad  = math.pi / 2
        alpha_rad = 0.0
        gamma_rad = math.atan2(r12, r22)
    else:
        beta_rad  = math.atan2(-r31, math.sqrt(r11**2 + r21**2))
        alpha_rad = math.atan2(r21, r11)
        gamma_rad = math.atan2(r32, r33)

    roll_deg  = math.degrees(gamma_rad)
    pitch_deg = math.degrees(beta_rad)
    yaw_deg   = math.degrees(alpha_rad)

    return px, py, pz, roll_deg, pitch_deg, yaw_deg


# %% [2] PARAMÈTRES DE L'ÉTUDE DE RÉPÉTABILITÉ CARTÉSIENNE (2^6 = 64 COMBINAISONS)
# Position nominale de Pick & Place mesurée (en degrés)
angles_nominaux_deg = [6.4, -29.0, -41.3, 0.0, -17.0, 5.5]
#angles_nominaux_deg = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
# Erreur maximale (±) de chaque articulation (en degrés)
erreurs_joints_deg = [0.017, 0.048, 0.027, 0.113, 0.415, 0.113]

# 1. Calcul de la pose nominale (cible / position demandée)
x_nom, y_nom, z_nom, roll_nom, pitch_nom, yaw_nom = calculer_pose_mgd(angles_nominaux_deg)

print("=" * 96)
print(" ÉTUDE DE LA RÉPÉTABILITÉ CARTÉSIENNE - NIRYO NED2 (2^6 = 64 COMBINAISONS)")
print("=" * 96)
print(f"Angles nominaux (deg) : {angles_nominaux_deg}")
print(f"Erreurs max ± (deg)   : {erreurs_joints_deg}")
print(f"Position nominale     : X = {x_nom:9.4f} mm | Y = {y_nom:9.4f} mm | Z = {z_nom:9.4f} mm")
print(f"Orientation nominale  : Roll = {roll_nom:8.3f}° | Pitch = {pitch_nom:8.3f}° | Yaw = {yaw_nom:8.3f}°")
print("-" * 96)
print(f"{'N°':>2} | {'Signes (J1..J6)':<17} | {'X (mm)':>9} | {'Y (mm)':>9} | {'Z (mm)':>9} | "
      f"{'dX (mm)':>8} | {'dY (mm)':>8} | {'dZ (mm)':>8} | {'Err XY':>8} | {'Err 3D':>8}")
print("-" * 96)

# 2. Calcul des 64 combinaisons (-1 et +1 pour chacun des 6 joints)
resultats = []
for idx, signes in enumerate(itertools.product((-1, 1), repeat=6), start=1):
    angles_comb = [
        j_nom + s * err
        for j_nom, s, err in zip(angles_nominaux_deg, signes, erreurs_joints_deg)
    ]

    x, y, z, roll, pitch, yaw = calculer_pose_mgd(angles_comb)
    dx = x - x_nom
    dy = y - y_nom
    dz = z - z_nom
    err_xy = math.hypot(dx, dy)
    err_3d = math.sqrt(dx**2 + dy**2 + dz**2)

    signes_str = ",".join("+" if s > 0 else "-" for s in signes)
    print(f"{idx:2d} | [{signes_str}] | {x:9.4f} | {y:9.4f} | {z:9.4f} | "
          f"{dx:+8.4f} | {dy:+8.4f} | {dz:+8.4f} | {err_xy:8.4f} | {err_3d:8.4f}")

    resultats.append({
        "idx": idx,
        "signes": signes,
        "signes_str": signes_str,
        "angles": angles_comb,
        "x": x, "y": y, "z": z,
        "dx": dx, "dy": dy, "dz": dz,
        "err_xy": err_xy,
        "err_3d": err_3d,
        "roll": roll, "pitch": pitch, "yaw": yaw,
    })

# 3. Identification des pires cas (erreurs maximales)
pire_xy = max(resultats, key=lambda r: r["err_xy"])
pire_3d = max(resultats, key=lambda r: r["err_3d"])
ex_aequo_xy = [r["idx"] for r in resultats if abs(r["err_xy"] - pire_xy["err_xy"]) < 1e-9]
ex_aequo_3d = [r["idx"] for r in resultats if abs(r["err_3d"] - pire_3d["err_3d"]) < 1e-9]
max_abs_dx = max(abs(r["dx"]) for r in resultats)
max_abs_dy = max(abs(r["dy"]) for r in resultats)
max_abs_dz = max(abs(r["dz"]) for r in resultats)

print("=" * 96)
print(" RÉSUMÉ DES ERREURS MAXIMALES")
print("=" * 96)
print(f"Erreur max axe par axe : |dX|_max = {max_abs_dx:.4f} mm | |dY|_max = {max_abs_dy:.4f} mm | |dZ|_max = {max_abs_dz:.4f} mm")
print(f"\n[Plan XY] Erreur maximale (epsilon_max XY) = {pire_xy['err_xy']:.4f} mm")
print(f"  -> Combinaison(s) : N°{ex_aequo_xy} (ex. N°{pire_xy['idx']} [{pire_xy['signes_str']}])")
print(f"  -> Angles (deg)   : {[round(a, 4) for a in pire_xy['angles']]}")
print(f"  -> Position       : X = {pire_xy['x']:.4f} mm (dX = {pire_xy['dx']:+.4f}), Y = {pire_xy['y']:.4f} mm (dY = {pire_xy['dy']:+.4f})")

print(f"\n[Espace 3D] Erreur euclidienne maximale (epsilon_max 3D) = {pire_3d['err_3d']:.4f} mm")
print(f"  -> Combinaison(s) : N°{ex_aequo_3d} (ex. N°{pire_3d['idx']} [{pire_3d['signes_str']}])")
print(f"  -> Angles (deg)   : {[round(a, 4) for a in pire_3d['angles']]}")
print(f"  -> Position       : X = {pire_3d['x']:.4f} mm (dX = {pire_3d['dx']:+.4f}), "
      f"Y = {pire_3d['y']:.4f} mm (dY = {pire_3d['dy']:+.4f}), "
      f"Z = {pire_3d['z']:.4f} mm (dZ = {pire_3d['dz']:+.4f})")
print("=" * 96)


# %% [3] GRAPHIQUES (Nuage des 64 points et cercle d'erreur maximale)
xs = np.array([r["x"] for r in resultats])
ys = np.array([r["y"] for r in resultats])
zs = np.array([r["z"] for r in resultats])

fig = plt.figure(figsize=(14, 6.2))
fig.suptitle(
    f"Étude de la répétabilité cartésienne (2⁶ = 64 combinaisons)\n"
    f"Angles nominaux : {angles_nominaux_deg}°  |  "
    f"ε_max (XY) = {pire_xy['err_xy']:.4f} mm  |  ε_max (3D) = {pire_3d['err_3d']:.4f} mm",
    fontsize=12, fontweight="bold"
)

# --- Graphique 1 : Plan XY (identique au schéma du tableau) ---
ax1 = fig.add_subplot(1, 2, 1)
ax1.scatter(xs, ys, color="royalblue", s=28, alpha=0.8, zorder=3, label="64 combinaisons (± erreur)")
ax1.scatter([x_nom], [y_nom], color="red", s=70, zorder=5, label="Position nominale (cible)")
ax1.scatter(
    [pire_xy["x"]], [pire_xy["y"]],
    color="darkorange", edgecolor="black", s=90, zorder=6,
    label=f"Pire cas XY (N°{pire_xy['idx']})"
)

# Cercle de rayon epsilon_max (XY) centré sur la position nominale
cercle = Circle(
    (x_nom, y_nom), pire_xy["err_xy"],
    fill=False, color="crimson", linestyle="--", linewidth=1.6, zorder=4,
    label=f"Cercle ε_max XY = {pire_xy['err_xy']:.4f} mm"
)
ax1.add_patch(cercle)

# Segment reliant la position nominale au point le plus éloigné dans le plan XY
ax1.plot([x_nom, pire_xy["x"]], [y_nom, pire_xy["y"]], color="black", linewidth=1.6, zorder=4)
milieu_x = (x_nom + pire_xy["x"]) / 2
milieu_y = (y_nom + pire_xy["y"]) / 2
ax1.annotate(
    f"ε_max = {pire_xy['err_xy']:.4f} mm",
    xy=(milieu_x, milieu_y),
    xytext=(12, 12), textcoords="offset points",
    fontsize=9, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.25", fc="lightyellow", ec="gray", alpha=0.9),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.0)
)

marge_xy = pire_xy["err_xy"] * 1.48
ax1.set_xlim(x_nom - marge_xy, x_nom + marge_xy)
ax1.set_ylim(y_nom - marge_xy, y_nom + marge_xy)
ax1.set_aspect("equal", adjustable="box")
ax1.set_title("Dispersion dans le plan XY (mm)", fontsize=11, fontweight="bold")
ax1.set_xlabel("X (mm)")
ax1.set_ylabel("Y (mm)")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper right", fontsize=8)

# --- Graphique 2 : Dispersion 3D (X, Y, Z) ---
ax2 = fig.add_subplot(1, 2, 2, projection="3d")
ax2.scatter(xs, ys, zs, color="royalblue", s=26, alpha=0.8, label="64 combinaisons")
ax2.scatter([x_nom], [y_nom], [z_nom], color="red", s=70, label="Position nominale")
ax2.scatter(
    [pire_3d["x"]], [pire_3d["y"]], [pire_3d["z"]],
    color="darkorange", edgecolor="black", s=90,
    label=f"Pire cas 3D (N°{pire_3d['idx']} : {pire_3d['err_3d']:.4f} mm)"
)
ax2.plot(
    [x_nom, pire_3d["x"]], [y_nom, pire_3d["y"]], [z_nom, pire_3d["z"]],
    color="black", linewidth=1.8, linestyle="-", label=f"ε_max 3D = {pire_3d['err_3d']:.4f} mm"
)

marge_3d = pire_3d["err_3d"] * 1.25
ax2.set_xlim(x_nom - marge_3d, x_nom + marge_3d)
ax2.set_ylim(y_nom - marge_3d, y_nom + marge_3d)
ax2.set_zlim(z_nom - marge_3d, z_nom + marge_3d)
ax2.set_title("Dispersion dans l'espace 3D (X, Y, Z)", fontsize=11, fontweight="bold")
ax2.set_xlabel("X (mm)")
ax2.set_ylabel("Y (mm)")
ax2.set_zlabel("Z (mm)")
ax2.legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.show()

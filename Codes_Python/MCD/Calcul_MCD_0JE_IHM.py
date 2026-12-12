# %% [1] MODÈLE CINÉMATIQUE DIRECT (MCD) — MATRICE JACOBIENNE COMPLÈTE 0_J_E (6x6 : 0_ω_E et 0_v_E)
# =================================================================================================
# RÉSUMÉ DU FONCTIONNEMENT DE CE PROGRAMME :
#   1. Calcul symbolique du MGD : multiplie les matrices de transformation homogènes élémentaires
#      T0_1 * T1_2 * T2_3 * T3_4 * T4_5 * T5_6 * T6_E  -->  T0_E (pose de l'effecteur E dans R0).
#   2. Construction de la Matrice Jacobienne complète ⁰J_E(q) (6x6) selon la convention française
#      du Torseur Cinématique (cours du Prof. O. Chocron) :
#        - Bloc supérieur (3x6) : ⁰J_ω = [⁰z_1, ⁰z_2, ⁰z_3, ⁰z_4, ⁰z_5, ⁰z_6] (vitesses de rotation)
#          où chaque colonne ⁰z_i correspond à la 3ème colonne (axe local Z_i de rotation de
#          l'articulation i) extraite de la matrice cumulée ⁰T_i.
#        - Bloc inférieur (3x6) : ⁰J_v = ∂(Px, Py, Pz) / ∂(J1..J6) (vitesses de translation
#          obtenues par dérivation partielle symbolique du vecteur position de l'effecteur).
#   3. Calcul du torseur cinématique de l'effecteur E exprimé dans le repère de base R0 :
#        [ ⁰ω_E ]   [ ⁰J_ω(q) ]
#        [ ⁰v_E ] = [ ⁰J_v(q) ] · J̇
#   4. Interface Graphique (IHM Tkinter) permettant la saisie directe de J̇1..J̇6 en rad/s
#      (inclut un bouton pour le Cas Cinématique Unitaire J̇_i = 1 rad/s à J = 0° :
#       ⁰ω_E = [2, -3, 1]^T rad/s, ⁰v_E = [-313.75, 370.95, 881.60]^T mm/s).
# =================================================================================================
import math
import numpy as np
import sympy as sp

print("\n--- 1. CONSTRUCTION SYMBOLIQUE DU MGD ET DU MCD (0_J_E 6x6 — NIRYO NED2) ---")

# 1. Variables articulaires symboliques (les 6 angles articulaires J1 à J6, en radians)
J1, J2, J3, J4, J5, J6 = sp.symbols("J1 J2 J3 J4 J5 J6")
articulations = [J1, J2, J3, J4, J5, J6]  # Liste des 6 variables pour les boucles de dérivation

# 2. Longueurs géométriques fixes du Niryo Ned 2 (en millimètres, issues de niryo_ned2.urdf.xacro)
L0  = 101.3   # Hauteur de la base jusqu'à l'épaule (repère 0 -> repère 1)
L1  = 65.0    # Hauteur de l'épaule jusqu'à l'axe J2 (repère 1 -> repère 2)
L2x = 12.0    # Déport (offset) selon X entre J2 et J3
L2  = 221.0   # Longueur du bras principal (entre J2 et J3)
L3x = 32.5    # Déport du coude (entre J3 et J4)
L3  = 65.0    # Longueur initiale de l'avant-bras (repère 3 -> repère 4)
L4  = 170.0   # Longueur finale de l'avant-bras (repère 4 -> repère 5)
L5x = 9.25    # Déport transversal du poignet entre J5 et J6 (explique pourquoi det(⁰J_E) != 0 en J5 = 0°)
L5  = 19.7    # Distance axiale entre J5 et la bride J6
L6  = 113.5   # Longueur de la pince (de la bride J6 jusqu'au centre de l'effecteur E)

# 3. Matrices de transformation homogènes élémentaires 4x4 (Méthode : Solide × Articulaire)
#    Structure de chaque matrice homogène Ti_j :
#      - Sous-matrice 3x3 (haut-gauche) : Matrice de rotation R
#      - 3ème colonne (indice 2)        : Axe local Z de rotation de l'articulation
#      - 4ème colonne (indice 3)        : Vecteur de translation (x, y, z) en mm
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

# Translation fixe le long de la pince (L6 = 113.5 mm) et rotation d'alignement du repère final E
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

# 4. Produits cumulés ⁰T_i (transformation depuis le repère de base R0 jusqu'à chaque articulation i)
#    Ces matrices intermédiaires sont indispensables car la 3ème colonne de ⁰T_i donne le vecteur
#    unitaire ⁰z_i (direction de l'axe de rotation de l'articulation i exprimée dans la base R0).
T0_2 = T0_1 * T1_2
T0_3 = T0_2 * T2_3
T0_4 = T0_3 * T3_4
T0_5 = T0_4 * T4_5
T0_6 = T0_5 * T5_6
T0_E = T0_6 * T6_E   # Matrice homogène globale du MGD (de la base R0 jusqu'à l'effecteur E)

# 5. Sous-matrice Jacobienne de Translation ⁰J_v (3x6, en mm/rad)
#    On extrait les coordonnées cartésiennes (Px, Py, Pz) situées dans la 4ème colonne (indice 3) de T0_E :
Px = T0_E[0, 3]  # Coordonnée X de l'effecteur dans R0 (en mm)
Py = T0_E[1, 3]  # Coordonnée Y de l'effecteur dans R0 (en mm)
Pz = T0_E[2, 3]  # Coordonnée Z de l'effecteur dans R0 (en mm)

#    On dérive symboliquement Px, Py, Pz par rapport à chaque angle J1..J6 (sp.diff = dérivée partielle ∂P/∂Ji) :
#    Ligne 0 : [∂Px/∂J1, ∂Px/∂J2, ∂Px/∂J3, ∂Px/∂J4, ∂Px/∂J5, ∂Px/∂J6]
#    Ligne 1 : [∂Py/∂J1, ∂Py/∂J2, ∂Py/∂J3, ∂Py/∂J4, ∂Py/∂J5, ∂Py/∂J6]
#    Ligne 2 : [∂Pz/∂J1, ∂Pz/∂J2, ∂Pz/∂J3, ∂Pz/∂J4, ∂Pz/∂J5, ∂Pz/∂J6]
Jv_sym = sp.Matrix([
    [sp.diff(Px, j) for j in articulations],
    [sp.diff(Py, j) for j in articulations],
    [sp.diff(Pz, j) for j in articulations],
])

# 6. Sous-matrice Jacobienne de Rotation ⁰J_w (3x6, sans dimension [rad/rad])
#    Puisque chaque liaison pivot i tourne autour de son axe local Z_i, sa contribution à la vitesse
#    angulaire ⁰ω_E est le vecteur unitaire ⁰z_i (3 premières lignes de la 3ème colonne [:3, 2] de ⁰T_i) :
z1 = T0_1[:3, 2]  # Axe de rotation de J1 dans R0 -> à J=0°, vaut [0,  0, 1]^T
z2 = T0_2[:3, 2]  # Axe de rotation de J2 dans R0 -> à J=0°, vaut [0, -1, 0]^T
z3 = T0_3[:3, 2]  # Axe de rotation de J3 dans R0 -> à J=0°, vaut [0, -1, 0]^T
z4 = T0_4[:3, 2]  # Axe de rotation de J4 dans R0 -> à J=0°, vaut [1,  0, 0]^T
z5 = T0_5[:3, 2]  # Axe de rotation de J5 dans R0 -> à J=0°, vaut [0, -1, 0]^T
z6 = T0_6[:3, 2]  # Axe de rotation de J6 dans R0 -> à J=0°, vaut [1,  0, 0]^T

#    On juxtapose horizontalement (hstack) les 6 colonnes pour former la sous-matrice 3x6 ⁰J_w :
Jw_sym = sp.Matrix.hstack(z1, z2, z3, z4, z5, z6)

# 7. Matrice Jacobienne Complète ⁰J_E (6x6) — Convention française du Torseur Cinématique :
#       On empile verticalement (vstack) :
#      - Bloc supérieur (lignes 0, 1, 2) : ⁰J_w (vitesse de rotation ⁰ω_E, résultante du torseur)
#      - Bloc inférieur (lignes 3, 4, 5) : ⁰J_v (vitesse de translation ⁰v_E, moment du torseur en E)
J0_E_sym = sp.Matrix.vstack(Jw_sym, Jv_sym)

# 8. Compilation numérique rapide avec sp.lambdify :
#    Transforme les expressions symboliques SymPy en fonctions numériques NumPy ultra-rapides.
print("Compilation des fonctions numériques (MGD + Jacobienne 6x6 0_J_E)...")
calc_T0_E = sp.lambdify(articulations, T0_E, "numpy")      # Fonction : (J1..J6 en rad) -> Matrice T0_E (4x4)
calc_J0_E = sp.lambdify(articulations, J0_E_sym, "numpy")  # Fonction : (J1..J6 en rad) -> Matrice ⁰J_E (6x6)

# 9. Plafonds physiques réels de vitesse articulaire du Niryo Ned 2 (extraits du dépôt officiel ned_ros) :
#    - Plafonds théoriques internes à 200 % (avant application du facteur d'échelle 0.5) :
#        * J1..J5 sont limités par MoveIt! (joint_limits.yaml) : [1.570, 1.047, 1.570, 3.140, 3.140] rad/s
#        * J6 est limité par le registre matériel du servomoteur Dynamixel XL430
#          (dynamixels_params.yaml : velocity_profile = 100 * 0.229 tr/min = 22.9 tr/min = 2.398 rad/s)
#    - Dans arm_state.py (spécifique au Ned 2) : velocity_scaling_factor = percentage / 200.0
#      Ainsi, lorsque l'utilisateur règle "Vitesse = 100 %" dans Niryo Studio, le facteur appliqué vaut
#      100 / 200 = 0.5 (soit exactement 50 % des limites théoriques de base) !
VMAX_BASE_200_RAD_S = np.array([1.570, 1.047, 1.570, 3.140, 3.140, 2.398], dtype=float)
VMAX_NIRYO_100_RAD_S = VMAX_BASE_200_RAD_S * 0.5  # Plafonds à 100 % Niryo : [0.785, 0.5235, 0.785, 1.570, 1.570, 1.199] rad/s


def extraire_rpy(R):
    """
    Extrait les angles d'orientation Roll (rotation autour de X0), Pitch (rotation autour de Y0)
    et Yaw (rotation autour de Z0) en radians à partir de la sous-matrice de rotation 3x3 de T0_E.
    """
    r11, r12, r13 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r21, r22, r23 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r31, r32, r33 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])

    if r11 == 0.0 and r21 == 0.0:
        beta_rad = math.pi / 2.0
        alpha_rad = 0.0
        gamma_rad = math.atan2(r12, r22)
    else:
        beta_rad = math.atan2(-r31, math.sqrt(r11**2 + r21**2))
        alpha_rad = math.atan2(r21, r11)
        gamma_rad = math.atan2(r32, r33)

    return gamma_rad, beta_rad, alpha_rad


def calculer_mcd_numerique(angles_deg, q_dot_rad_s):
    """
    Fonction principale d'évaluation numérique du MGD et du MCD :
      - Entrées :
          angles_deg  : liste des 6 angles articulaires actuels J1..J6 (en degrés)
          q_dot_rad_s : vecteur des 6 vitesses articulaires J̇1..J̇6 (en rad/s)
      - Sorties (dictionnaire) :
          pos_mm  : position cartésienne [Px, Py, Pz] de l'effecteur (en mm)
          rpy_rad : orientation [Roll, Pitch, Yaw] de l'effecteur (en rad)
          J_num   : matrice Jacobienne 6x6 numérique évaluée dans cette posture
          w_rad_s : vecteur vitesse de rotation de l'effecteur ⁰ω_E = [ωx, ωy, ωz] (en rad/s)
          v_mm_s  : vecteur vitesse de translation de l'effecteur ⁰v_E = [vx, vy, vz] (en mm/s)
          det_J   : déterminant de la matrice Jacobienne (en m³) ; si det_J == 0 -> singularité !
    """
    # 1. Conversion des angles articulaires de degrés en radians
    angles_rad = [math.radians(a) for a in angles_deg]
    q_dot = np.asarray(q_dot_rad_s, dtype=float)

    # 2. Évaluation numérique de la matrice homogène T0_E (4x4) et de la Jacobienne ⁰J_E (6x6)
    T_num = np.asarray(calc_T0_E(*angles_rad), dtype=float)
    J_num = np.asarray(calc_J0_E(*angles_rad), dtype=float)

    # 3. Extraction de la position (Px, Py, Pz) et de l'orientation (Roll, Pitch, Yaw)
    pos_mm = T_num[:3, 3]
    rpy_rad = extraire_rpy(T_num[:3, :3])

    # 4. Équation fondamentale du MCD : produit matriciel entre la Jacobienne 6x6 et le vecteur colonne J̇ (6x1)
    #    En Python/NumPy, l'opérateur '@' réalise la multiplication matricielle : twist = ⁰J_E(q) · J̇
    twist = J_num @ q_dot
    w_rad_s = twist[:3]  # Les 3 premières composantes sont la vitesse angulaire ⁰ω_E = [ωx, ωy, ωz] (rad/s)
    v_mm_s = twist[3:]   # Les 3 dernières composantes sont la vitesse linéaire  ⁰v_E = [vx, vy, vz] (mm/s)

    # 5. Calcul du déterminant det(⁰J_E) (en convertissant les 3 lignes de Jv de mm en mètres
    #    afin d'exprimer le déterminant en unité SI [m³] et d'éviter un facteur d'échelle de 10⁹)
    J_m = J_num.copy()
    J_m[3:, :] /= 1000.0
    det_J = float(np.linalg.det(J_m))

    return {
        "pos_mm": pos_mm,
        "rpy_rad": rpy_rad,
        "J_num": J_num,
        "v_mm_s": v_mm_s,
        "w_rad_s": w_rad_s,
        "det_J": det_J,
    }


print("Modèle MCD prêt en mémoire !")


# %% [2] INTERFACE GRAPHIQUE IHM (Angles J1..J6 + Vitesses Articulaires J_point [rad/s])
import tkinter as tk
from tkinter import ttk, messagebox


def ouvrir_ihm_mcd():
    fenetre = tk.Tk()
    fenetre.title("IHM — MCD & Commande Cinématique Niryo Ned2 (0_J_E : 0_v_E et 0_w_E)")
    fenetre.resizable(True, True)

    fenetre.lift()
    fenetre.attributes("-topmost", True)
    fenetre.after(200, lambda: fenetre.attributes("-topmost", False))

    cadre_principal = ttk.Frame(fenetre, padding=12)
    cadre_principal.pack(fill="both", expand=True)

    # Titre
    lbl_titre = ttk.Label(
        cadre_principal,
        text="Calcul du MCD (Matrice Jacobienne ⁰J_E) — Vitesses ⁰v_E et ⁰ω_E",
        font=("Segoe UI", 12, "bold"),
    )
    lbl_titre.pack(anchor="w", pady=(0, 6))

    # Conteneur supérieur en 2 colonnes : (Gauche) Angles J1..J6 | (Droite) Vitesses articulaires J_point (rad/s)
    cadre_haut = ttk.Frame(cadre_principal)
    cadre_haut.pack(fill="x", pady=(0, 8))

    # --- COLONNE GAUCHE : Angles Articulaires J1..J6 (°) ---
    cadre_angles = ttk.LabelFrame(cadre_haut, text=" 1. Posture : Angles Articulaires J1..J6 (°) ", padding=10)
    cadre_angles.pack(side="left", fill="both", expand=True, padx=(0, 6))

    noms_joints = ["J1", "J2", "J3", "J4", "J5", "J6"]
    entrees_angles = []

    for i, nom in enumerate(noms_joints):
        lbl = ttk.Label(cadre_angles, text=f"Angle {nom} (°) :", font=("Segoe UI", 9, "bold"), width=13)
        lbl.grid(row=i, column=0, padx=4, pady=3, sticky="w")

        entree = ttk.Entry(cadre_angles, font=("Consolas", 10), width=12, justify="right")
        entree.insert(0, "0.0")
        entree.grid(row=i, column=1, padx=4, pady=3)
        entrees_angles.append(entree)

    def remettre_angles_zero():
        for e in entrees_angles:
            e.delete(0, tk.END)
            e.insert(0, "0.0")
        calculer_et_afficher()

    btn_zero_angles = ttk.Button(cadre_angles, text="Posture Home (Tous à 0°)", command=remettre_angles_zero)
    btn_zero_angles.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(6, 0))

    # --- COLONNE DROITE : Saisie directe des Vitesses Articulaires J̇ (rad/s) ---
    cadre_vitesses = ttk.LabelFrame(
        cadre_haut,
        text=" 2. Vitesses Articulaires J̇1..J̇6 (rad/s) ",
        padding=10,
    )
    cadre_vitesses.pack(side="left", fill="both", expand=True, padx=(6, 0))

    # Tableau des 6 vitesses articulaires J_point_1 .. J_point_6
    entrees_jdot = []
    labels_lim_info = []

    ttk.Label(cadre_vitesses, text="Joint", font=("Segoe UI", 8, "bold")).grid(row=0, column=0, sticky="w")
    ttk.Label(cadre_vitesses, text="J̇_i (rad/s)", font=("Segoe UI", 8, "bold")).grid(row=0, column=1)
    ttk.Label(cadre_vitesses, text="Max à 100% Niryo", font=("Segoe UI", 8, "bold")).grid(row=0, column=2, sticky="w")

    for i, nom in enumerate(noms_joints):
        vmax_100 = VMAX_NIRYO_100_RAD_S[i]
        ttk.Label(cadre_vitesses, text=f"J̇{i+1} ({nom}) :", font=("Segoe UI", 9, "bold")).grid(
            row=i + 1, column=0, padx=3, pady=3, sticky="w"
        )

        e_jd = ttk.Entry(cadre_vitesses, font=("Consolas", 10), width=12, justify="right")
        e_jd.insert(0, "1.0")
        e_jd.grid(row=i + 1, column=1, padx=4, pady=3)
        entrees_jdot.append(e_jd)

        lbl_info = ttk.Label(
            cadre_vitesses,
            text=f"{vmax_100:.4f} rad/s ({math.degrees(vmax_100):.1f}°/s)",
            font=("Consolas", 8),
            foreground="#444444",
        )
        lbl_info.grid(row=i + 1, column=2, padx=4, pady=3, sticky="w")
        labels_lim_info.append(lbl_info)

    # Boutons rapides pour tester J_point = 1 rad/s (tous ou colonne par colonne)
    cadre_raccourcis = ttk.Frame(cadre_vitesses)
    cadre_raccourcis.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(6, 0))

    def fixer_jdot_unitaire(indice_unique=None):
        for i, e_jd in enumerate(entrees_jdot):
            e_jd.delete(0, tk.END)
            if indice_unique is None or i == indice_unique:
                e_jd.insert(0, "1.0")
            else:
                e_jd.insert(0, "0.0")
        calculer_et_afficher()

    ttk.Button(cadre_raccourcis, text="Tous J̇ = 1 rad/s", command=lambda: fixer_jdot_unitaire(None)).pack(
        side="left", expand=True, fill="x", padx=1
    )
    for idx_j in range(6):
        ttk.Button(
            cadre_raccourcis,
            text=f"J̇{idx_j+1}=1",
            width=6,
            command=lambda k=idx_j: fixer_jdot_unitaire(k),
        ).pack(side="left", padx=1)

    # --- ZONE D'AFFICHAGE DES RÉSULTATS (Matrice 0_J_E 6x6, 0_v_E et 0_w_E) ---
    cadre_resultats = ttk.LabelFrame(
        cadre_principal,
        text=" 3. Résultats : Matrice Jacobienne ⁰J_E (6×6), Vitesse Linéaire ⁰v_E et Vitesse Angulaire ⁰ω_E ",
        padding=8,
    )
    cadre_resultats.pack(fill="both", expand=True, pady=(0, 8))

    zone_texte = tk.Text(
        cadre_resultats,
        height=24,
        width=98,
        font=("Consolas", 9),
        state="disabled",
        bg="#ffffff",
        relief="solid",
        borderwidth=1,
    )
    scroll_y = ttk.Scrollbar(cadre_resultats, orient="vertical", command=zone_texte.yview)
    zone_texte.configure(yscrollcommand=scroll_y.set)
    zone_texte.pack(side="left", fill="both", expand=True)
    scroll_y.pack(side="right", fill="y")

    def afficher_texte(contenu):
        zone_texte.configure(state="normal")
        zone_texte.delete("1.0", tk.END)
        zone_texte.insert(tk.END, contenu)
        zone_texte.configure(state="disabled")

    def calculer_et_afficher(*_):
        angles_deg = []
        for i, e_ang in enumerate(entrees_angles):
            txt = e_ang.get().strip().replace(",", ".")
            if txt == "":
                txt = "0.0"
                e_ang.insert(0, "0.0")
            try:
                angles_deg.append(float(txt))
            except ValueError:
                messagebox.showerror("Erreur", f"Angle J{i+1} invalide : '{e_ang.get()}'")
                return

        q_dot_rad_s = []
        for i, e_jd in enumerate(entrees_jdot):
            txt = e_jd.get().strip().replace(",", ".")
            if txt == "":
                txt = "0.0"
                e_jd.insert(0, "0.0")
            try:
                q_dot_rad_s.append(float(txt))
            except ValueError:
                messagebox.showerror("Erreur", f"Vitesse J̇{i+1} invalide : '{e_jd.get()}'")
                return

        res = calculer_mcd_numerique(angles_deg, q_dot_rad_s)
        Px, Py, Pz = res["pos_mm"]
        roll_rad, pitch_rad, yaw_rad = res["rpy_rad"]
        J_num = res["J_num"]
        vx, vy, vz = res["v_mm_s"]
        wx, wy, wz = res["w_rad_s"]
        det_J = res["det_J"]

        norme_v_mm = math.sqrt(vx**2 + vy**2 + vz**2)
        norme_w_rad = math.sqrt(wx**2 + wy**2 + wz**2)

        # Formatage de la matrice 0_J_E (6x6) — Convention Torseur Cinématique : Jw en haut, Jv en bas
        lignes_J = []
        etiquettes_lignes = [
            "ωx /dJ (rad/rad)",
            "ωy /dJ (rad/rad)",
            "ωz /dJ (rad/rad)",
            "dPx/dJ (mm/rad)",
            "dPy/dJ (mm/rad)",
            "dPz/dJ (mm/rad)",
        ]
        for r in range(6):
            vals_str = " ".join(f"{J_num[r, c]:10.3f}" for c in range(6))
            lignes_J.append(f"  {etiquettes_lignes[r]:16s} │ {vals_str} │")
            if r == 2:
                lignes_J.append("  ─────────────────┼──────────────────────────────────────────────────────────────────┤")

        alerte_sing = "  [!] ATTENTION : Posture proche d'une SINGULARITÉ cinématique (det ≈ 0) !" if abs(det_J) < 1e-5 else ""

        texte_final = (
            f"Posture J1..J6 (°)   : [{', '.join(f'{a:.2f}°' for a in angles_deg)}]\n"
            f"Pose MGD (Effecteur) : X = {Px:8.2f} mm | Y = {Py:8.2f} mm | Z = {Pz:8.2f} mm  ||  "
            f"Roll = {math.degrees(roll_rad):6.2f}° | Pitch = {math.degrees(pitch_rad):6.2f}° | Yaw = {math.degrees(yaw_rad):6.2f}°\n"
            f"Vitesses J̇ (rad/s)   : [{', '.join(f'{w:.4f}' for w in q_dot_rad_s)}] rad/s\n"
            f"Vitesses J̇ (°/s)     : [{', '.join(f'{math.degrees(w):.2f}°/s' for w in q_dot_rad_s)}]\n"
            f"══════════════════════════════════════════════════════════════════════════════════════════\n"
            f"1) MATRICE JACOBIENNE COMPLÈTE ⁰J_E(q) = [ ⁰J_ω ; ⁰J_v ] (6×6)   [ det(⁰J_E) = {det_J:.6e} m³ ]{alerte_sing}\n"
            f"                     {' '.join(f'     Col J{c+1}' for c in range(6))}\n"
            f"  ─────────────────┌──────────────────────────────────────────────────────────────────┐\n"
            + "\n".join(lignes_J)
            + "\n  ─────────────────└──────────────────────────────────────────────────────────────────┘\n\n"
            f"2) VITESSE DE ROTATION DE L'EFFECTEUR (Résultante) : ⁰ω_E = ⁰J_ω(q) · J̇\n"
            f"   • ωx (autour de X0) = {wx:9.4f} rad/s   ({math.degrees(wx):8.2f} °/s)\n"
            f"   • ωy (autour de Y0) = {wy:9.4f} rad/s   ({math.degrees(wy):8.2f} °/s)\n"
            f"   • ωz (autour de Z0) = {wz:9.4f} rad/s   ({math.degrees(wz):8.2f} °/s)\n"
            f"   ► Norme ||⁰ω_E||    = {norme_w_rad:9.4f} rad/s   ({math.degrees(norme_w_rad):8.2f} °/s)\n\n"
            f"3) VITESSE DE TRANSLATION DE L'EFFECTEUR (Moment)  : ⁰v_E = ⁰J_v(q) · J̇\n"
            f"   • Vx (dPx/dt) = {vx:10.3f} mm/s   ({vx/1000.0:8.5f} m/s)\n"
            f"   • Vy (dPy/dt) = {vy:10.3f} mm/s   ({vy/1000.0:8.5f} m/s)\n"
            f"   • Vz (dPz/dt) = {vz:10.3f} mm/s   ({vz/1000.0:8.5f} m/s)\n"
            f"   ► Norme ||⁰v_E|| = {norme_v_mm:10.3f} mm/s   ({norme_v_mm/1000.0:8.5f} m/s)"
        )

        afficher_texte(texte_final)

    # Navigation avec la touche [Entrée] dans les champs d'angles et de vitesses
    toutes_entrees = entrees_angles + entrees_jdot
    for idx, ent in enumerate(toutes_entrees):
        def sur_entree(event, i=idx):
            calculer_et_afficher()
            suiv = (i + 1) % len(toutes_entrees)
            toutes_entrees[suiv].focus_set()
            toutes_entrees[suiv].selection_range(0, tk.END)

        ent.bind("<Return>", sur_entree)
        ent.bind("<KP_Enter>", sur_entree)

    # Boutons d'action en bas
    cadre_boutons = ttk.Frame(cadre_principal)
    cadre_boutons.pack(fill="x")

    btn_calc = ttk.Button(cadre_boutons, text="Calculer ⁰J_E, ⁰v_E et ⁰ω_E", command=calculer_et_afficher)
    btn_calc.pack(side="left", expand=True, fill="x", padx=(0, 6), ipady=5)

    def tout_reinitialiser():
        for e in entrees_angles:
            e.delete(0, tk.END)
            e.insert(0, "0.0")
        for e in entrees_jdot:
            e.delete(0, tk.END)
            e.insert(0, "1.0")
        calculer_et_afficher()
        entrees_angles[0].focus_set()

    btn_reset = ttk.Button(cadre_boutons, text="Réinitialiser (J = 0°, J̇ = 1 rad/s)", command=tout_reinitialiser)
    btn_reset.pack(side="left", expand=True, fill="x", padx=(6, 0), ipady=5)

    # Premier calcul automatique à l'ouverture (J = 0°, J_point = 1 rad/s)
    calculer_et_afficher()

    fenetre.update_idletasks()
    largeur = max(860, fenetre.winfo_reqwidth())
    hauteur = max(680, fenetre.winfo_reqheight() + 10)
    fenetre.geometry(f"{largeur}x{hauteur}")
    fenetre.minsize(820, 620)

    entrees_angles[0].focus_set()
    fenetre.mainloop()


if __name__ == "__main__":
    ouvrir_ihm_mcd()
# %%

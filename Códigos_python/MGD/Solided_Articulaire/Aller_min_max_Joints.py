# %% [1] MODÈLE ALGÉBRIQUE (Solide × Articulaire)
import sympy as sp
import numpy as np
import math
from math import pi
from IPython.display import display

print("\n--- 1. CALCUL DU MODÈLE GÉOMÉTRIQUE DIRECT (SOLIDE x ARTICULAIRE) ---")

# 1. Variables symboliques
J1, J2, J3, J4, J5, J6 = sp.symbols('J1 J2 J3 J4 J5 J6')

# 2. Longueurs géométriques fixes du Niryo Ned2 (en mm) - Base identique à Calcule_Solide_x_Articulaire.py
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

print("Construction des matrices de transformation (Solide x Articulaire)...")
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

# 3. Multiplication globale de la chaîne cinématique
print("Multiplication des matrices T0_E = T0_1 * T1_2 * T2_3 * T3_4 * T4_5 * T5_6 * T6_E...")
T0_E = T0_1 * T1_2 * T2_3 * T3_4 * T4_5 * T5_6 * T6_E

Px_geo = T0_E[0, 3]
Py_geo = T0_E[1, 3]
Pz_geo = T0_E[2, 3]
R0_E_geo = T0_E[:3, :3]

print("Compilation des équations pour exécution rapide (lambdify)...")
calc_Px = sp.lambdify((J1, J2, J3, J4, J5, J6), Px_geo, "numpy")
calc_Py = sp.lambdify((J1, J2, J3, J4, J5, J6), Py_geo, "numpy")
calc_Pz = sp.lambdify((J1, J2, J3, J4, J5, J6), Pz_geo, "numpy")
calc_R  = sp.lambdify((J1, J2, J3, J4, J5, J6), R0_E_geo, "numpy")

def extraire_rpy(R):
    """
    Extrait les angles Roll (gamma/phi), Pitch (beta/theta), Yaw (alpha/psi) en radians
    à partir de la matrice de rotation 3x3 (identique à Calcule_Solide_x_Articulaire.py).
    """
    r11, r12, r13 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r21, r22, r23 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r31, r32, r33 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    
    # Calcul des angles Roll-Pitch-Yaw en radians
    if r11 == 0 and r21 == 0:
        beta_rad  = math.pi / 2
        alpha_rad = 0.0
        gamma_rad = math.atan2(r12, r22)
    else:
        beta_rad  = math.atan2(-r31, math.sqrt(r11**2 + r21**2))
        alpha_rad = math.atan2(r21, r11)
        gamma_rad = math.atan2(r32, r33)
        
    return gamma_rad, beta_rad, alpha_rad

def diff_angle_deg(a_deg, b_deg):
    """Calcule l'écart angulaire absolu minimal en degrés (gère le saut -180°/+180°)."""
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)

def diff_angle_rad(a_rad, b_rad):
    """Calcule l'écart angulaire absolu minimal en radians (gère le saut -pi/+pi)."""
    return abs((a_rad - b_rad + np.pi) % (2 * np.pi) - np.pi)

print("\nModèle prêt en mémoire !")


# %% [2] VALIDATION PHYSIQUE ET NUMÉRIQUE SUR LE ROBOT
import math
import time
import traceback
import numpy as np
from pyniryo2 import NiryoRobot

# Liste des angles avec des positions variées et extrêmes pour valider le MGD (en degrés)
testes_graus = [  # tudo a zero para facilitar a leitura
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],          # 1. Position neutre
    [-171.88, 0.0, 0.0, 0.0, 0.0, 0.0],      # 2. Min J1
    [171.88, 0.0, 0.0, 0.0, 0.0, 0.0],       # 3. Max J1
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    # [0.0, -105.0, 0.0, 0.0, 0.0, 0.0],     # 4. Min J2 (dehors table)
    [0.0, -54.0, 0.0, 0.0, 0.0, 0.0],        # 4. Min J2 (sur la table)
    [0.0, 34.96, 0.0, 0.0, 0.0, 0.0],        # 5. Max J2
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -76.78, 0.0, 0.0, 0.0],       # 6. Min J3
    [0.0, 0.0, 87.0, 0.0, 0.0, 0.0],         # 7. Max J3
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, -119.75, 0.0, 0.0],      # 8. Min J4
    [0.0, 0.0, 0.0, 119.75, 0.0, 0.0],       # 9. Max J4
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, -110.01, 0.0],      # 10. Min J5
    [0.0, 0.0, 0.0, 0.0, 110.17, 0.0],       # 11. Max J5
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, -144.96],      # 12. Min J6
    [0.0, 0.0, 0.0, 0.0, 0.0, 144.96],       # 13. Max J6
]

print("\n==========================================================")
print(" 2. CONNEXION AU ROBOT ET EXÉCUTION DE LA VALIDATION PHYSIQUE")
print("==========================================================")

ip_robot = "169.254.200.200"

try:
    robot = NiryoRobot(ip_robot)
    print(f"SUCCÈS : Connecté au robot sur l'IP {ip_robot}\n")
    
    for i, angulos_graus in enumerate(testes_graus):
        print(f"---[ Point de Test {i+1} ]--------------------------------------")
        print(f"Commande des articulations vers : {angulos_graus}°")
        
        # Convertit des degrés en radians (float Python pur pour compatibilité pyniryo2)
        angulos_comando_rad = [math.radians(float(a)) for a in angulos_graus]
        
        # 1. Commande physiquement le robot
        robot.arm.move_joints(angulos_comando_rad)
        time.sleep(1.0) # Temps pour garantir la stabilisation
        
        # 2. Lit les angles RÉELS des encodeurs (utilisés effectivement dans le calcul)
        juntas_reais = [float(a) for a in robot.arm.get_joints()]
        j1, j2, j3, j4, j5, j6 = juntas_reais
        juntas_reais_deg = [round(math.degrees(a), 3) for a in juntas_reais]
        juntas_reais_rad = [round(a, 4) for a in juntas_reais]
        print(f"Angles réels (encodeurs) : {juntas_reais_deg}°  |  {juntas_reais_rad} rad\n")
        
        # 3. Utilise le MGD pour calculer la pose théorique (avec les articulations réelles)
        x_teo_mm = float(calc_Px(j1, j2, j3, j4, j5, j6))
        y_teo_mm = float(calc_Py(j1, j2, j3, j4, j5, j6))
        z_teo_mm = float(calc_Pz(j1, j2, j3, j4, j5, j6))
        
        R_teo = calc_R(j1, j2, j3, j4, j5, j6)
        roll_teo_rad, pitch_teo_rad, yaw_teo_rad = extraire_rpy(R_teo)
        roll_teo_deg  = math.degrees(roll_teo_rad)
        pitch_teo_deg = math.degrees(pitch_teo_rad)
        yaw_teo_deg   = math.degrees(yaw_teo_rad)
        
        # 4. Lit la pose cartésienne que le cerveau interne du robot a calculée (via URDF)
        pose_real = robot.arm.get_pose()
        
        # Convertit de mètres en millimètres (position) et lit l'orientation RPY
        x_real_mm = float(pose_real.x) * 1000.0
        y_real_mm = float(pose_real.y) * 1000.0
        z_real_mm = float(pose_real.z) * 1000.0
        
        roll_real_rad  = float(pose_real.roll)
        pitch_real_rad = float(pose_real.pitch)
        yaw_real_rad   = float(pose_real.yaw)
        roll_real_deg  = math.degrees(roll_real_rad)
        pitch_real_deg = math.degrees(pitch_real_rad)
        yaw_real_deg   = math.degrees(yaw_real_rad)
        
        # 5. Calcule l'écart / erreur absolue (Position et Orientation)
        erro_x = abs(x_teo_mm - x_real_mm)
        erro_y = abs(y_teo_mm - y_real_mm)
        erro_z = abs(z_teo_mm - z_real_mm)
        erro_global_dist = math.sqrt(erro_x**2 + erro_y**2 + erro_z**2)
        
        erro_roll_deg  = diff_angle_deg(roll_teo_deg, roll_real_deg)
        erro_pitch_deg = diff_angle_deg(pitch_teo_deg, pitch_real_deg)
        erro_yaw_deg   = diff_angle_deg(yaw_teo_deg, yaw_real_deg)
        
        erro_roll_rad  = diff_angle_rad(roll_teo_rad, roll_real_rad)
        erro_pitch_rad = diff_angle_rad(pitch_teo_rad, pitch_real_rad)
        erro_yaw_rad   = diff_angle_rad(yaw_teo_rad, yaw_real_rad)
        
        print(" [POSITION (mm)]")
        print(f" > Calcul Théorique (MGD) : X= {x_teo_mm:7.2f} mm | Y= {y_teo_mm:7.2f} mm | Z= {z_teo_mm:7.2f} mm")
        print(f" > Lecture Réelle (Robot) : X= {x_real_mm:7.2f} mm | Y= {y_real_mm:7.2f} mm | Z= {z_real_mm:7.2f} mm")
        print(f" > Erreur Axe par Axe     : dX={erro_x:7.2f} mm | dY={erro_y:7.2f} mm | dZ={erro_z:7.2f} mm")
        print(f" > Écart Euclidien        : {erro_global_dist:7.2f} mm")
        
        print("\n [ORIENTATION Roll-Pitch-Yaw (degrés / radians)]")
        print(f" > Calcul Théorique (MGD) : Roll={roll_teo_deg:7.2f}° ({roll_teo_rad:6.3f} rad) | Pitch={pitch_teo_deg:7.2f}° ({pitch_teo_rad:6.3f} rad) | Yaw={yaw_teo_deg:7.2f}° ({yaw_teo_rad:6.3f} rad)")
        print(f" > Lecture Réelle (Robot) : Roll={roll_real_deg:7.2f}° ({roll_real_rad:6.3f} rad) | Pitch={pitch_real_deg:7.2f}° ({pitch_real_rad:6.3f} rad) | Yaw={yaw_real_deg:7.2f}° ({yaw_real_rad:6.3f} rad)")
        print(f" > Erreur Orientation     : dRoll={erro_roll_deg:6.2f}° ({erro_roll_rad:5.3f} rad) | dPitch={erro_pitch_deg:6.2f}° ({erro_pitch_rad:5.3f} rad) | dYaw={erro_yaw_deg:6.2f}° ({erro_yaw_rad:5.3f} rad)\n")

    # Revient à la position initiale à la fin
    print("Retour à la position Home...")
    robot.arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    
    robot.end()
    print("Tests terminés avec succès.")

except Exception as e:
    print(f"\n[!] Erreur lors de la connexion ou de l'opération du robot : {e}")
    traceback.print_exc()
    print("Vérifiez si le robot est allumé et si le câble/réseau est ok.")
# %%

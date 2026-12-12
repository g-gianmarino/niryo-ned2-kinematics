# Le Niryo Ned 2 va au centre, puis parcourt une trajectoire continue
# (cercle ou ellipse) dans n'importe quel plan (horizontal XY, vertical YZ/XZ ou incliné 3D)
# en adaptant automatiquement l'orientation (roll, pitch, yaw) de la pince selon le plan,
# et enregistre un tableau CSV (t, X, Y, Z, Roll, Pitch, Yaw, J1..J6) tout au long du mouvement.
import csv
import time
import math
import threading
from datetime import datetime
from pathlib import Path
from threading import Event
import numpy as np
import roslibpy
from pyniryo2 import NiryoRobot

# Compatibilité pyniryo2 avec NumPy 2.x (execute_trajectory_from_poses utilise np.Inf)
if not hasattr(np, "Inf"):
    np.Inf = np.inf

ip_robot = "169.254.200.200"

# ==========================================================================================
# EXPORT DU TABLEAU CSV (facilement modifiable pour fonctionner sur n'importe quel ordinateur)
# ==========================================================================================
#   - None : crée automatiquement un sous-dossier "Exports_CSV" à côté de ce script
#            (fonctionne sur n'importe quel PC — Windows, Linux ou macOS — sans rien changer)
#   - Ou indiquez un chemin personnalisé (chaîne de caractères ou Path), par exemple :
#            DOSSIER_EXPORT_CSV = r"D:\NIRYO\Documentation\Visualização calculos\MGI"
#            DOSSIER_EXPORT_CSV = Path.home() / "Desktop" / "Resultats_Niryo"
DOSSIER_EXPORT_CSV = None

# Unité des angles dans le tableau CSV et l'affichage (Roll, Pitch, Yaw et J1..J6) :
#   "deg" (degrés) ou "rad" (radians)
UNITE_ANGLES = "deg"

# Fréquence d'enregistrement du tableau CSV (Hz) :
#   - 12.0 Hz (défaut) : génère environ ~60 points sur une trajectoire de ~5 s
#                        (encodeurs réels /joint_states 50 Hz + MGD auto-calibré sur la pince)
#   - 15.0 / 20.0 / 50.0 Hz : davantage de points (50 Hz = 100 % des mesures natives des encodeurs)
#   - None : utilise uniquement /niryo_robot/robot_state brut (~5 Hz, ~25-30 points)
FREQUENCE_MESURE_HZ = 10.0

# ==========================================================================================
# ORIENTATION ET COORDONNÉES DE LA TRAJECTOIRE
# ==========================================================================================
# Orientation de la pince (roll, pitch, yaw) en radians :
#   - None : calcul automatique selon le plan des coordonnées :
#       * Plan horizontal (XY)     -> (0, +pi/2, 0) : pince vers le bas
#       * Plan vertical (YZ ou XZ) -> (0, 0, 0)     : pince horizontale vers l'avant
#       * Plan incliné (3D)        -> pince perpendiculaire au plan (pitch/yaw adaptés)
#   - Tuple (roll, pitch, yaw) en rad : force une orientation manuelle
#       ex: orientation_manuelle = (0.0, math.radians(30), 0.0)
orientation_manuelle = None

# Coordonnées [X, Y, Z] en mm :
#   1er point = centre, suivi des 4 points cardinaux de la courbe (ou seulement 2 demi-axes).
#   - Si les demi-axes sont égaux   -> Cercle
#   - Si les demi-axes diffèrent    -> Ellipse
#   Note Ned 2 avec pince (L6 ≈ 113.5 mm) : en vertical (pitch = 0°), privilégiez X >= 280 mm
#   pour éviter la butée arrière de l'articulation J2 (+35° max).
#
# --- Exemple actif : 
testes_xyz = [
    [380, 0, 230],     # Centre
     [380, 70, 230],   # Point 1 (+Y, rayon = 140 mm)
     [380, 0, 300],     # Point 2 (+Z, rayon = 140 mm)
     [380, -70, 230],  # Point 3 (-Y, rayon = 140 mm)
     [380, 0, 160],      # Point 4 (-Z, rayon = 140 mm)
]

# --- Autres exemples prêts à l'emploi (tous vérifiés avec pince Ned 2, décommentez celui souhaité) ---
#
# === CERCLES ===
# # Cercle vertical MAXIMAL dans le plan YZ (X = 380 mm, rayon = 140 mm / diamètre = 280 mm, pitch auto = 0°) :
# #   Z ∈ [90, 370] mm (sécurité table), Y ∈ [-140, +140] mm, sans singularité poignet (|J5| >= 14°)
# testes_xyz = [
#     [380, 0, 230],     # Centre
#     [380, 140, 230],   # Point 1 (+Y, rayon = 140 mm)
#     [380, 0, 370],     # Point 2 (+Z, rayon = 140 mm)
#     [380, -140, 230],  # Point 3 (-Y, rayon = 140 mm)
#     [380, 0, 90],      # Point 4 (-Z, rayon = 140 mm)
# ]
#
# #Cercle vertical dans le plan YZ, PETIT CIRCLE :
#testes_xyz = [
#     [380, 0, 230],     # Centre
#     [380, 70, 230],   # Point 1 (+Y, rayon = 140 mm)
#     [380, 0, 300],     # Point 2 (+Z, rayon = 140 mm)
#     [380, -70, 230],  # Point 3 (-Y, rayon = 140 mm)
#     [380, 0, 160],      # Point 4 (-Z, rayon = 140 mm)
# ]
#
# # Cercle vertical dans le plan XZ (Y = 0 mm, rayon = 50 mm, pitch auto = 0°) :
# testes_xyz = [
#     [310, 0, 260],    # Centre
#     [360, 0, 260],    # Point 1 (+X, rayon = 50 mm)
#     [310, 0, 310],    # Point 2 (+Z, rayon = 50 mm)
#     [260, 0, 260],    # Point 3 (-X, rayon = 50 mm)
#     [310, 0, 210],    # Point 4 (-Z, rayon = 50 mm)
# ]
#
# # Cercle horizontal dans le plan XY (Z = 250 mm, rayon = 60 mm, pitch auto = 90°) :
# testes_xyz = [
#     [220, 0, 250],    # Centre
#     [280, 0, 250],    # Point 1 (+X, rayon = 60 mm)
#     [220, 60, 250],   # Point 2 (+Y, rayon = 60 mm)
#     [160, 0, 250],    # Point 3 (-X, rayon = 60 mm)
#     [220, -60, 250],  # Point 4 (-Y, rayon = 60 mm)
# ]
#
# === ELLIPSES ===
# # Ellipse verticale dans le plan YZ (X = 300 mm, demi-axes 80 x 50 mm, pitch auto = 0°) :
# testes_xyz = [
#     [300, 0, 260],    # Centre
#     [300, 80, 260],   # Point 1 (+Y, demi-axe = 80 mm)
#     [300, 0, 310],    # Point 2 (+Z, demi-axe = 50 mm)
#     [300, -80, 260],  # Point 3 (-Y, demi-axe = 80 mm)
#     [300, 0, 210],    # Point 4 (-Z, demi-axe = 50 mm)
# ]
#
# # Ellipse verticale dans le plan XZ (Y = 0 mm, demi-axes 50 x 40 mm, pitch auto = 0°) :
# testes_xyz = [
#     [310, 0, 260],    # Centre
#     [360, 0, 260],    # Point 1 (+X, demi-axe = 50 mm)
#     [310, 0, 300],    # Point 2 (+Z, demi-axe = 40 mm)
#     [260, 0, 260],    # Point 3 (-X, demi-axe = 50 mm)
#     [310, 0, 220],    # Point 4 (-Z, demi-axe = 40 mm)
# ]
#
# # Ellipse horizontale dans le plan XY (Z = 250 mm, demi-axes 60 x 80 mm, pitch auto = 90°) :
# testes_xyz = [
#     [220, 0, 250],    # Centre
#     [280, 0, 250],    # Point 1 (+X, demi-axe = 60 mm)
#     [220, 80, 250],   # Point 2 (+Y, demi-axe = 80 mm)
#     [160, 0, 250],    # Point 3 (-X, demi-axe = 60 mm)
#     [220, -80, 250],  # Point 4 (-Y, demi-axe = 80 mm)
# ]

pas_deg = 5            # écart angulaire entre points intermédiaires (5° -> 18 segments/quadrant, 72 au total)
dist_smoothing = 0.005 # lissage de trajectoire en mètres (5 mm) pour un mouvement continu fluide


def pose_m(x_mm, y_mm, z_mm, roll, pitch, yaw):
    """Convertit (x, y, z) en mm vers une pose [x, y, z, roll, pitch, yaw] en m / rad."""
    return [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0, roll, pitch, yaw]


def analyser_courbe(coords_xyz, orientation_forcee=None):
    """
    Analyse le centre et les points fournis pour déterminer :
      - les 4 vecteurs cardinaux (demi-axes) autour du centre,
      - le plan (Horizontal XY, Vertical YZ, Vertical XZ ou Incliné 3D),
      - la forme (Cercle, Ellipse ou Ellipse asymétrique),
      - l'orientation (roll, pitch, yaw) adaptée au plan.
    """
    if len(coords_xyz) not in (3, 5):
        raise ValueError(
            "testes_xyz doit contenir 1 centre + 4 points cardinaux (5 lignes) "
            "ou 1 centre + 2 demi-axes (3 lignes)."
        )

    centre = np.asarray(coords_xyz[0], dtype=float)
    points = [np.asarray(p, dtype=float) for p in coords_xyz[1:]]

    if len(points) == 2:
        v1 = points[0] - centre
        v2 = points[1] - centre
        vecteurs = [v1, v2, -v1, -v2]
    else:
        vecteurs = [p - centre for p in points]

    rayons = [float(np.linalg.norm(v)) for v in vecteurs]
    if any(r < 1e-6 for r in rayons):
        raise ValueError("Un des points coïncide avec le centre (demi-axe nul).")

    # Normale au plan défini par les deux premiers demi-axes
    normale = np.cross(vecteurs[0], vecteurs[1])
    norme_n = float(np.linalg.norm(normale))
    if norme_n < 1e-6:
        raise ValueError("Les points 1 et 2 sont colinéaires avec le centre : impossible de définir un plan.")
    n = normale / norme_n

    # Détection du plan et orientation automatique (roll, pitch, yaw)
    tol_plan = 1e-3
    if abs(n[2]) > 1.0 - tol_plan:
        plan = "Horizontal (XY)"
        plan_code = "XY"
        rpy_auto = (0.0, math.pi / 2.0, 0.0)  # pince vers le bas
    elif abs(n[0]) > 1.0 - tol_plan:
        plan = "Vertical (YZ)"
        plan_code = "YZ"
        rpy_auto = (0.0, 0.0, 0.0)            # pince horizontale vers l'avant
    elif abs(n[1]) > 1.0 - tol_plan:
        plan = "Vertical (XZ)"
        plan_code = "XZ"
        rpy_auto = (0.0, 0.0, 0.0)            # pince horizontale vers l'avant
    else:
        plan = "Incliné (3D)"
        plan_code = "3D"
        # Oriente la normale vers l'avant (+X) et/ou vers le bas (-Z) pour que l'outil reste atteignable
        if n[0] < 0.0 or (abs(n[0]) < 1e-6 and n[2] > 0.0):
            n = -n
        horiz = math.hypot(n[0], n[1])
        pitch_auto = math.atan2(-n[2], horiz)
        yaw_auto = math.atan2(n[1], n[0]) if horiz > 1e-6 else 0.0
        rpy_auto = (0.0, pitch_auto, yaw_auto)

    rpy = orientation_forcee if orientation_forcee is not None else rpy_auto

    # Détection de la forme (Cercle vs Ellipse vs Ellipse asymétrique)
    tol_mm = 0.5
    sym_13 = float(np.linalg.norm(vecteurs[0] + vecteurs[2])) <= tol_mm
    sym_24 = float(np.linalg.norm(vecteurs[1] + vecteurs[3])) <= tol_mm
    ortho = abs(float(np.dot(vecteurs[0], vecteurs[1]))) <= tol_mm * max(rayons[0], rayons[1])

    if sym_13 and sym_24 and ortho and abs(rayons[0] - rayons[1]) <= tol_mm:
        forme = "Cercle"
        forme_code = "Cercle"
    elif sym_13 and sym_24:
        forme = "Ellipse"
        forme_code = "Ellipse"
    else:
        forme = "Ellipse asymétrique (4 quadrants)"
        forme_code = "Ellipse_Asym"

    # Vérification de coplanarité des points 3 et 4
    ecart_plan = max(abs(float(np.dot(v, n))) for v in vecteurs)

    return {
        "centre": centre,
        "vecteurs": vecteurs,
        "rayons": rayons,
        "normale": n,
        "plan": plan,
        "plan_code": plan_code,
        "forme": forme,
        "forme_code": forme_code,
        "rpy": rpy,
        "ecart_plan_mm": ecart_plan,
    }


def generer_poses_trajectoire(info, pas_angulaire_deg=5):
    """
    Génère la liste complète des poses [x, y, z, roll, pitch, yaw] (en m / rad)
    en partant du robot déjà placé au Centre :
    (Centre actuel) -> Point 1 -> courbe fermée lisse passant exactement par les 4 points cardinaux -> retour au Centre.
    Sur chaque quadrant (t de 0 à pi/2) : P(t) = C + cos(t)*va + sin(t)*vb.
      - Pour des points symétriques, cela donne exactement le cercle ou l'ellipse mathématique.
      - Pour des points asymétriques, les 4 arcs elliptiques se raccordent sans cassure.
    """
    centre = info["centre"]
    vecteurs = info["vecteurs"]
    roll, pitch, yaw = info["rpy"]

    p1 = centre + vecteurs[0]
    poses = [
        pose_m(p1[0], p1[1], p1[2], roll, pitch, yaw),              # Point 1 (départ de la courbe depuis le Centre)
    ]

    n_par_quadrant = max(1, round(90.0 / pas_angulaire_deg))
    for q in range(4):
        va = vecteurs[q]
        vb = vecteurs[(q + 1) % 4]
        for i in range(1, n_par_quadrant + 1):
            t = (math.pi / 2.0) * i / n_par_quadrant
            pt = centre + math.cos(t) * va + math.sin(t) * vb
            poses.append(pose_m(pt[0], pt[1], pt[2], roll, pitch, yaw))

    poses.append(pose_m(centre[0], centre[1], centre[2], roll, pitch, yaw))  # Retour au Centre (fin de mesure)
    return poses


# Longueurs géométriques fixes du Niryo Ned 2 (en mm, issues de niryo_ned2.urdf.xacro)
_L0, _L1, _L2X, _L2 = 101.3, 65.0, 12.0, 221.0
_L3X, _L3, _L4, _L5X, _L5 = 32.5, 65.0, 170.0, 9.25, 19.7
_L6_DEFAUT = 113.5  # Longueur de la pince par défaut (auto-calibrée via /robot_state)


def mgd_ned2_T0_6(q_rad):
    """Calcule la matrice homogène T0_6 (base -> bride J6, en mm) du Niryo Ned 2."""
    c1, s1, c2, s2, c3, s3, c4, s4, c5, s5, c6, s6 = [
        f(float(a)) for a in q_rad for f in (math.cos, math.sin)
    ]
    T0_1 = np.array([[c1, -s1, 0.0, 0.0], [s1, c1, 0.0, 0.0], [0.0, 0.0, 1.0, _L0], [0.0, 0.0, 0.0, 1.0]])
    T1_2 = np.array([[c2, -s2, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [s2, c2, 0.0, _L1], [0.0, 0.0, 0.0, 1.0]])
    T2_3 = np.array([[-s3, -c3, 0.0, _L2X], [c3, -s3, 0.0, _L2], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    T3_4 = np.array([[c4, -s4, 0.0, _L3X], [0.0, 0.0, -1.0, -_L3], [s4, c4, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    T4_5 = np.array([[c5, -s5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-s5, -c5, 0.0, _L4], [0.0, 0.0, 0.0, 1.0]])
    T5_6 = np.array([[c6, -s6, 0.0, _L5X], [0.0, 0.0, -1.0, -_L5], [s6, c6, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return T0_1 @ T1_2 @ T2_3 @ T3_4 @ T4_5 @ T5_6


def mgd_ned2_pose(q_rad, L6=_L6_DEFAUT):
    """Calcule [X_mm, Y_mm, Z_mm, roll_rad, pitch_rad, yaw_rad] depuis les 6 angles J1..J6 (rad)."""
    T0_6 = mgd_ned2_T0_6(q_rad)
    T6_E = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, L6], [0.0, 0.0, 0.0, 1.0]])
    T0_E = T0_6 @ T6_E
    R = T0_E[:3, :3]
    r11, r12, r21, r22 = float(R[0, 0]), float(R[0, 1]), float(R[1, 0]), float(R[1, 1])
    r31, r32, r33 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    if abs(r11) < 1e-12 and abs(r21) < 1e-12:
        pitch = math.pi / 2.0 if r31 <= 0.0 else -math.pi / 2.0
        yaw = 0.0
        roll = math.atan2(r12, r22)
    else:
        pitch = math.atan2(-r31, math.hypot(r11, r21))
        yaw = math.atan2(r21, r11)
        roll = math.atan2(r32, r33)
    return [float(T0_E[0, 3]), float(T0_E[1, 3]), float(T0_E[2, 3]), roll, pitch, yaw]


def estimer_L6_depuis_robot(js_t, js_q, rs_t, rs_pose):
    """
    Auto-calibre la longueur d'outil L6 (mm) à partir de /niryo_robot/robot_state,
    afin que le MGD corresponde exactement à l'outil monté sur le robot (pince, sans outil, etc.).
    """
    if len(rs_t) == 0 or len(js_t) < 2:
        return _L6_DEFAUT
    q_rs = np.column_stack([np.interp(rs_t, js_t, js_q[:, j]) for j in range(6)])
    estimations = []
    for k in range(len(rs_t)):
        T0_6 = mgd_ned2_T0_6(q_rs[k])
        l6_k = float(np.dot(rs_pose[k, :3] - T0_6[:3, 3], T0_6[:3, 2]))
        if -50.0 <= l6_k <= 250.0:
            estimations.append(l6_k)
    return float(np.median(estimations)) if estimations else _L6_DEFAUT


class EnregistreurTrajectoire:
    """
    Enregistre en temps réel, pendant l'exécution de la trajectoire sur le Niryo Ned 2 :
      - /joint_states            : angles articulaires (J1..J6) à ~50 Hz
      - /niryo_robot/robot_state : position (X, Y, Z) et orientation (Roll, Pitch, Yaw) à ~5 Hz
    Permet d'exporter à la fréquence choisie (FREQUENCE_MESURE_HZ, ex: 12 Hz -> ~60 points)
    ou à la cadence brute de /niryo_robot/robot_state (~5 Hz) si FREQUENCE_MESURE_HZ=None.
    """

    def __init__(self, client):
        self.client = client
        self._lock = threading.Lock()
        self._actif = threading.Event()
        self._rs_t = []
        self._rs_pose = []  # [x_mm, y_mm, z_mm, roll_rad, pitch_rad, yaw_rad]
        self._js_t = []
        self._js_q = []     # [j1..j6 en rad]

        self._sub_js = roslibpy.Topic(client, "/joint_states", "sensor_msgs/JointState")
        self._sub_rs = roslibpy.Topic(client, "/niryo_robot/robot_state", "niryo_robot_msgs/RobotState")

    def _on_joint_states(self, msg):
        if not self._actif.is_set():
            return
        t_pc = time.perf_counter()
        pos = [float(x) for x in msg["position"][:6]]
        with self._lock:
            self._js_t.append(t_pc)
            self._js_q.append(pos)

    def _on_robot_state(self, msg):
        if not self._actif.is_set():
            return
        t_pc = time.perf_counter()
        p = msg.get("position", {})
        rpy = msg.get("rpy", {})
        pose = [
            float(p.get("x", 0.0)) * 1000.0,
            float(p.get("y", 0.0)) * 1000.0,
            float(p.get("z", 0.0)) * 1000.0,
            float(rpy.get("roll", 0.0)),
            float(rpy.get("pitch", 0.0)),
            float(rpy.get("yaw", 0.0)),
        ]
        with self._lock:
            self._rs_t.append(t_pc)
            self._rs_pose.append(pose)

    def demarrer(self):
        self._sub_js.subscribe(self._on_joint_states)
        self._sub_rs.subscribe(self._on_robot_state)
        time.sleep(0.2)
        self._actif.set()

    def arreter(self):
        self._actif.clear()
        if self.client.is_connected:
            try:
                self._sub_js.unsubscribe()
            except Exception:
                pass
            try:
                self._sub_rs.unsubscribe()
            except Exception:
                pass

    def construire_lignes(self, unite_angles="deg", decouper_attente=True, freq_hz=FREQUENCE_MESURE_HZ):
        """
        Assemble les données synchronisées :
        retourne une liste de lignes [t_s, X_mm, Y_mm, Z_mm, Roll, Pitch, Yaw, J1, J2, J3, J4, J5, J6].
        - Si freq_hz est défini (ex: 12.0 Hz) et /joint_states est disponible :
          échantillonne les mesures réelles des encodeurs (~50 Hz) à freq_hz et calcule
          X, Y, Z, Roll, Pitch, Yaw par le MGD auto-calibré sur la pince réelle du robot.
        - Si freq_hz=None : utilise uniquement la cadence brute de /niryo_robot/robot_state (~5 Hz).
        - Si decouper_attente=True : supprime l'attente statique pendant la planification MoveIt
          et après le retour au Centre.
        """
        with self._lock:
            rs_t = np.asarray(self._rs_t, dtype=float)
            rs_pose = np.asarray(self._rs_pose, dtype=float)
            js_t = np.asarray(self._js_t, dtype=float)
            js_q = np.asarray(self._js_q, dtype=float)

        facteur = (180.0 / math.pi) if unite_angles == "deg" else 1.0

        # Mode haute précision à fréquence réglable (ex: 12 Hz -> ~60 points) via /joint_states + MGD
        if freq_hz is not None and len(js_t) >= 3:
            ordre_js = np.argsort(js_t)
            t_arr = js_t[ordre_js]
            q_arr = js_q[ordre_js]

            # Supprime d'éventuels doublons d'horodatage
            masque_u = np.concatenate(([True], np.diff(t_arr) > 1e-6))
            t_arr = t_arr[masque_u]
            q_arr = q_arr[masque_u]

            l6_reel = estimer_L6_depuis_robot(t_arr, q_arr, rs_t, rs_pose)
            pose_arr = np.asarray([mgd_ned2_pose(q, L6=l6_reel) for q in q_arr], dtype=float)

            # Découpage automatique de l'attente statique (à 50 Hz : seuils adaptés au pas dt ≈ 0.02 s)
            i_debut, i_fin = 0, len(t_arr) - 1
            if decouper_attente and len(t_arr) >= 3:
                dp_mm = np.linalg.norm(np.diff(pose_arr[:, :3], axis=0), axis=1)
                dq_deg = np.max(np.abs(np.degrees(np.diff(q_arr, axis=0))), axis=1)
                en_mouvement = np.where((dp_mm > 0.15) | (dq_deg > 0.08))[0] + 1
                if len(en_mouvement) > 0:
                    i_debut = max(0, int(en_mouvement[0]) - 1)
                    i_fin = int(en_mouvement[-1])

            t_arr = t_arr[i_debut : i_fin + 1]
            pose_arr = pose_arr[i_debut : i_fin + 1]
            q_arr = q_arr[i_debut : i_fin + 1]

            # Sous-échantillonnage régulier sur les vraies mesures à freq_hz (en gardant 1er et dernier point)
            if freq_hz < 45.0 and len(t_arr) > 2:
                duree = t_arr[-1] - t_arr[0]
                n_cible = max(2, int(round(duree * float(freq_hz))) + 1)
                t_cibles = np.linspace(t_arr[0], t_arr[-1], n_cible)
                indices_bruts = np.searchsorted(t_arr, t_cibles)
                indices = []
                for idx_raw, tc in zip(indices_bruts, t_cibles):
                    idx_raw = int(np.clip(idx_raw, 0, len(t_arr) - 1))
                    if idx_raw > 0 and abs(t_arr[idx_raw - 1] - tc) < abs(t_arr[idx_raw] - tc):
                        idx_raw -= 1
                    if not indices or idx_raw != indices[-1]:
                        indices.append(idx_raw)
                if indices[-1] != len(t_arr) - 1:
                    indices.append(len(t_arr) - 1)
                t_arr = t_arr[indices]
                pose_arr = pose_arr[indices]
                q_arr = q_arr[indices]

            t_rel = t_arr - t_arr[0]
            lignes = []
            for k in range(len(t_arr)):
                x_mm, y_mm, z_mm, r_rad, p_rad, y_rad = pose_arr[k]
                lignes.append([
                    float(t_rel[k]),
                    float(x_mm), float(y_mm), float(z_mm),
                    float(r_rad * facteur), float(p_rad * facteur), float(y_rad * facteur),
                    *[float(q_arr[k, j] * facteur) for j in range(6)],
                ])
            return lignes

        # Mode secours / brut : /niryo_robot/robot_state (~5 Hz) + interpolation de J1..J6
        if len(rs_t) == 0:
            return []

        if len(js_t) >= 2:
            ordre_js = np.argsort(js_t)
            js_t_trie = js_t[ordre_js]
            js_q_trie = js_q[ordre_js]
            q_sync = np.column_stack([
                np.interp(rs_t, js_t_trie, js_q_trie[:, j]) for j in range(6)
            ])
        elif len(js_t) == 1:
            q_sync = np.tile(js_q[0], (len(rs_t), 1))
        else:
            q_sync = np.full((len(rs_t), 6), np.nan, dtype=float)

        i_debut, i_fin = 0, len(rs_t) - 1
        if decouper_attente and len(rs_t) >= 3:
            dp_mm = np.linalg.norm(np.diff(rs_pose[:, :3], axis=0), axis=1)
            if np.all(np.isfinite(q_sync)):
                dq_deg = np.max(np.abs(np.degrees(np.diff(q_sync, axis=0))), axis=1)
            else:
                dq_deg = np.zeros_like(dp_mm)

            en_mouvement = np.where((dp_mm > 0.5) | (dq_deg > 0.25))[0] + 1
            if len(en_mouvement) > 0:
                i_debut = max(0, int(en_mouvement[0]) - 1)
                i_fin = int(en_mouvement[-1])

        rs_t = rs_t[i_debut : i_fin + 1]
        rs_pose = rs_pose[i_debut : i_fin + 1]
        q_sync = q_sync[i_debut : i_fin + 1]

        t_rel = rs_t - rs_t[0]
        lignes = []
        for k in range(len(rs_t)):
            x_mm, y_mm, z_mm, r_rad, p_rad, y_rad = rs_pose[k]
            lignes.append([
                float(t_rel[k]),
                float(x_mm), float(y_mm), float(z_mm),
                float(r_rad * facteur), float(p_rad * facteur), float(y_rad * facteur),
                *[float(q_sync[k, j] * facteur) for j in range(6)],
            ])
        return lignes


def afficher_apercu_terminal(lignes, info, unite_angles="deg"):
    """Affiche un aperçu formaté du tableau de mesures dans le terminal (sans créer de fichier)."""
    u = unite_angles
    n = len(lignes)
    pas_aff = 1 if n <= 35 else max(1, n // 30)
    entete_term = (
        f"{'t (s)':>7} | {'X (mm)':>7} | {'Y (mm)':>7} | {'Z (mm)':>7} | "
        f"{f'Roll({u})':>9} | {f'Pitch({u})':>10} | {f'Yaw({u})':>8} | "
        f"{'J1':>7} | {'J2':>7} | {'J3':>7} | {'J4':>7} | {'J5':>7} | {'J6':>7}"
    )
    sep = "-" * len(entete_term)
    print("\n" + "=" * len(entete_term))
    print(f" TABLEAU DE MESURES ({info['forme']} {info['plan']}) — {n} échantillons (angles en {u})")
    print("=" * len(entete_term))
    print(entete_term)
    print(sep)
    for k in range(0, n, pas_aff):
        r = lignes[k]
        j_str = " | ".join(f"{v:7.2f}" if np.isfinite(v) else "    ---" for v in r[7:])
        print(
            f"{r[0]:7.3f} | {r[1]:7.2f} | {r[2]:7.2f} | {r[3]:7.2f} | "
            f"{r[4]:9.2f} | {r[5]:10.2f} | {r[6]:8.2f} | {j_str}"
        )
    print(sep + "\n")


def exporter_tableau_csv(lignes, info, dossier_export=None, unite_angles="deg"):
    """
    Exporte le tableau CSV (format Excel séparateur ';', encodage UTF-8 BOM) avec 13 colonnes :
    t (s) ; X (mm) ; Y (mm) ; Z (mm) ; Roll ; Pitch ; Yaw ; J1 ; J2 ; J3 ; J4 ; J5 ; J6.
    """
    if unite_angles not in ("deg", "rad"):
        raise ValueError("UNITE_ANGLES doit être 'deg' ou 'rad'.")

    if dossier_export is None:
        dossier = Path(__file__).resolve().parent / "Exports_CSV"
    else:
        dossier = Path(dossier_export).expanduser()
    dossier.mkdir(parents=True, exist_ok=True)

    horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
    nom_fichier = f"Trajectoire_{info['forme_code']}_{info['plan_code']}_{horodatage}.csv"
    chemin_csv = dossier / nom_fichier

    u = unite_angles
    entetes = [
        "t (s)",
        "X (mm)", "Y (mm)", "Z (mm)",
        f"Roll ({u})", f"Pitch ({u})", f"Yaw ({u})",
        f"J1 ({u})", f"J2 ({u})", f"J3 ({u})",
        f"J4 ({u})", f"J5 ({u})", f"J6 ({u})",
    ]

    fmt_angle = "{:.3f}" if u == "deg" else "{:.5f}"

    with open(chemin_csv, mode="w", newline="", encoding="utf-8-sig") as f_csv:
        writer = csv.writer(f_csv, delimiter=";")
        writer.writerow(entetes)
        for row in lignes:
            ligne_fmt = [
                f"{row[0]:.4f}",
                f"{row[1]:.2f}", f"{row[2]:.2f}", f"{row[3]:.2f}",
                fmt_angle.format(row[4]), fmt_angle.format(row[5]), fmt_angle.format(row[6]),
                *[fmt_angle.format(v) if np.isfinite(v) else "" for v in row[7:]],
            ]
            writer.writerow(ligne_fmt)

    print(f" ▸ Tableau complet ({len(lignes)} lignes, 13 colonnes) exporté dans :\n   {chemin_csv}\n")
    return chemin_csv


def _projeter_dans_plan_2d(pts_mm, info):
    """Projette un tableau (N, 3) de points [X, Y, Z] en mm dans les 2 axes du plan de la trajectoire."""
    plan_code = info["plan_code"]
    if plan_code == "XY":
        return pts_mm[:, 0], pts_mm[:, 1], "X (mm)", "Y (mm)"
    if plan_code == "YZ":
        return pts_mm[:, 1], pts_mm[:, 2], "Y (mm)", "Z (mm)"
    if plan_code == "XZ":
        return pts_mm[:, 0], pts_mm[:, 2], "X (mm)", "Z (mm)"

    # Plan incliné 3D : repère orthonormé (u, v) dans le plan centré sur info["centre"]
    c = info["centre"]
    u_vec = info["vecteurs"][0] / np.linalg.norm(info["vecteurs"][0])
    v_vec = np.cross(info["normale"], u_vec)
    v_vec = v_vec / np.linalg.norm(v_vec)
    rel = pts_mm - c
    return rel @ u_vec, rel @ v_vec, "U dans le plan (mm)", "V dans le plan (mm)"


def afficher_graphique_2d_avec_export(lignes, poses_trajet, info, dossier_export=None, unite_angles="deg"):
    """
    Affiche le graphique 2D du plan de la trajectoire à l'échelle exacte 1:1 (set_aspect('equal')),
    avec un bouton interactif 'Exporter le tableau CSV' directement dans la fenêtre.
    Retourne True si l'utilisateur a déjà exporté via le bouton, False sinon.
    """
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    pts_mes = np.asarray([[r[1], r[2], r[3]] for r in lignes], dtype=float)
    pts_theo = np.vstack([
        info["centre"],
        np.asarray([[p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0] for p in poses_trajet], dtype=float),
    ])

    u_mes, v_mes, lbl_u, lbl_v = _projeter_dans_plan_2d(pts_mes, info)
    u_theo, v_theo, _, _ = _projeter_dans_plan_2d(pts_theo, info)
    u_c, v_c, _, _ = _projeter_dans_plan_2d(info["centre"].reshape(1, 3), info)

    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    fig.subplots_adjust(bottom=0.18, top=0.90)

    # Courbe théorique en pointillés + mesures réelles avec marqueurs
    ax.plot(u_theo, v_theo, "--", color="#999999", linewidth=1.3, label="Consigne théorique")
    ax.plot(u_mes, v_mes, "-o", color="#1f6feb", markersize=4.5, linewidth=1.6, label=f"Mesure réelle ({len(lignes)} pts)")
    ax.plot(u_c[0], v_c[0], "*", color="#d9381e", markersize=12, zorder=5, label="Centre (Départ / Arrivée)")

    # Échelle strictement 1:1 (cercle parfaitement rond) avec marge symétrique de 15 %
    all_u = np.concatenate([u_mes, u_theo])
    all_v = np.concatenate([v_mes, v_theo])
    span = max(float(np.ptp(all_u)), float(np.ptp(all_v)), 10.0)
    marge = 0.15 * span
    mid_u = 0.5 * (float(np.min(all_u)) + float(np.max(all_u)))
    mid_v = 0.5 * (float(np.min(all_v)) + float(np.max(all_v)))
    demi = 0.5 * span + marge
    ax.set_xlim(mid_u - demi, mid_u + demi)
    ax.set_ylim(mid_v - demi, mid_v + demi)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(lbl_u, fontsize=10, fontweight="bold")
    ax.set_ylabel(lbl_v, fontsize=10, fontweight="bold")
    ax.set_title(
        f"{info['forme']} — Plan {info['plan']} (échelle 1:1)\n"
        f"{len(lignes)} échantillons | durée = {lignes[-1][0]:.2f} s",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    etat = {"exporte": False}
    txt_statut = fig.text(0.5, 0.095, "Cliquez sur le bouton ci-dessous pour enregistrer le CSV (ou fermez la fenêtre).", ha="center", fontsize=8.5, color="#444444")

    ax_btn = fig.add_axes([0.30, 0.025, 0.40, 0.055])
    btn_csv = Button(ax_btn, "Exporter le tableau CSV", color="#e6f0ff", hovercolor="#cce0ff")

    def sur_clic_exporter(_event):
        if etat["exporte"]:
            return
        chemin = exporter_tableau_csv(
            lignes, info, dossier_export=dossier_export, unite_angles=unite_angles
        )
        etat["exporte"] = True
        btn_csv.label.set_text("CSV exporté ✓")
        btn_csv.color = "#d4edda"
        btn_csv.hovercolor = "#c3e6cb"
        txt_statut.set_text(f"Enregistré : {chemin.name}")
        txt_statut.set_color("#155724")
        fig.canvas.draw_idle()

    btn_csv.on_clicked(sur_clic_exporter)
    plt.show()
    return etat["exporte"]


def verifier_accessibilite(robot, info):
    """
    Vérifie par cinématique inverse (IK) du robot que le centre, les 4 points cardinaux
    et les 4 milieux de quadrants sont atteignables avant d'envoyer la trajectoire.
    Retourne la liste des points hors d'atteinte : [(nom, [x, y, z] en mm), ...].
    """
    centre = info["centre"]
    vecteurs = info["vecteurs"]
    roll, pitch, yaw = info["rpy"]

    points_cles = [("Centre", centre)]
    for q in range(4):
        va = vecteurs[q]
        vb = vecteurs[(q + 1) % 4]
        points_cles.append((f"Point {q + 1}", centre + va))
        pt_mid = centre + math.cos(math.pi / 4.0) * va + math.sin(math.pi / 4.0) * vb
        points_cles.append((f"Quadrant {q + 1} (45°)", pt_mid))

    hors_atteinte = []
    for nom, pt in points_cles:
        pose = pose_m(pt[0], pt[1], pt[2], roll, pitch, yaw)
        ok = False
        try:
            joints = robot.arm.inverse_kinematics(pose)
            if joints and len(joints) == 6:
                fk = robot.arm.forward_kinematics(joints)
                err_mm = math.dist([fk.x, fk.y, fk.z], pose[:3]) * 1000.0
                ok = err_mm < 10.0
        except Exception:
            ok = False

        if not ok:
            hors_atteinte.append((nom, [round(float(v), 1) for v in pt]))

    return hors_atteinte


def lire_angles(robot, nom):
    time.sleep(1.0)
    juntas = robot.arm.get_joints()
    print(f"---[ {nom} ]")
    print("Angles réels (deg) :", [round(float(np.degrees(a)), 3) for a in juntas])
    print("Angles réels (rad) :", [round(float(a), 4) for a in juntas], "\n")


def main():
    info = analyser_courbe(testes_xyz, orientation_forcee=orientation_manuelle)
    poses_trajet = generer_poses_trajectoire(info, pas_angulaire_deg=pas_deg)

    xc, yc, zc = info["centre"]
    r1, r2, r3, r4 = info["rayons"]
    roll, pitch, yaw = info["rpy"]

    robot = NiryoRobot(ip_robot)
    client = robot.arm.client
    enregistreur = None
    lignes = []
    traj_event = Event()
    traj_result = {}
    connexion_fermee = Event()

    def on_disconnect(*_args):
        # Stoppe immédiatement le ping interne de pyniryo2 pour éviter le spam "closed protocol"
        client.should_run = False
        connexion_fermee.set()
        traj_event.set()

    client.on("close", on_disconnect)

    try:
        print(f"Connecté au robot sur l'IP {ip_robot}")
        print(f"Forme  : {info['forme']} | Plan : {info['plan']}")
        print(f"Centre : ({xc:.1f}, {yc:.1f}, {zc:.1f}) mm")
        if info["forme"] == "Cercle":
            print(f"Rayon  : {r1:.1f} mm (diamètre = {2 * r1:.1f} mm / {2 * r1 / 10:.1f} cm)")
        elif info["forme"] == "Ellipse":
            print(f"Demi-axes : {r1:.1f} mm x {r2:.1f} mm (axes = {2 * r1:.1f} mm x {2 * r2:.1f} mm)")
        else:
            print(f"Demi-axes (P1..P4) : {r1:.1f}, {r2:.1f}, {r3:.1f}, {r4:.1f} mm")
        print(
            f"Orientation (RPY) : roll={math.degrees(roll):.1f}°, "
            f"pitch={math.degrees(pitch):.1f}°, yaw={math.degrees(yaw):.1f}°"
        )
        if info["ecart_plan_mm"] > 0.5:
            print(
                f"Attention : les 4 points ne sont pas parfaitement coplanaires "
                f"(écart max = {info['ecart_plan_mm']:.1f} mm)."
            )
        print()

        # Vérification préalable d'accessibilité (IK) pour éviter un échec silencieux
        print("Vérification de l'accessibilité (IK) des points clés...")
        hors_atteinte = verifier_accessibilite(robot, info)
        if hors_atteinte:
            print("ERREUR : Certains points sont hors de l'espace de travail du robot (limites articulaires) :")
            for nom, coords in hors_atteinte:
                print(f"  - {nom} : X={coords[0]} mm, Y={coords[1]} mm, Z={coords[2]} mm")
            print(
                "Conseil : en vertical (pitch = 0°), avancez X (ex: X >= 280-300 mm) "
                "ou réduisez le rayon / la hauteur Z."
            )
            return
        print("Tous les points clés sont atteignables.\n")

        # 1. Placement préalable au Centre (hors enregistrement)
        pose_centre = pose_m(xc, yc, zc, roll, pitch, yaw)
        print(f"Déplacement vers le Centre ({xc:.1f}, {yc:.1f}, {zc:.1f}) mm (hors mesure)...")
        robot.arm.move_pose(pose_centre)
        time.sleep(0.3)

        # 2. Démarrage de l'enregistrement temps réel au Centre (/niryo_robot/robot_state + /joint_states)
        enregistreur = EnregistreurTrajectoire(client)
        enregistreur.demarrer()

        # 3. Planifie puis exécute toute la trajectoire en continu :
        #    Centre -> Point 1 -> courbe complète -> retour au Centre
        print(
            f"Planification et exécution continue depuis le Centre ({len(poses_trajet)} points, "
            f"lissage={dist_smoothing*1000:.1f} mm)..."
        )

        def on_traj_done(result):
            traj_result["data"] = result
            traj_event.set()

        robot.trajectories.execute_trajectory_from_poses(
            poses_trajet, dist_smoothing=dist_smoothing, callback=on_traj_done
        )
        traj_terminee = traj_event.wait(timeout=120.0)
        if traj_terminee and not connexion_fermee.is_set():
            time.sleep(0.25)  # laisse arriver le dernier échantillon /robot_state au Centre
        enregistreur.arreter()

        # 4. Construit les mesures (du départ du Centre jusqu'au retour au Centre, sans créer de CSV)
        lignes = enregistreur.construire_lignes(
            unite_angles=UNITE_ANGLES, decouper_attente=True, freq_hz=FREQUENCE_MESURE_HZ
        )
        if lignes:
            afficher_apercu_terminal(lignes, info, unite_angles=UNITE_ANGLES)
        else:
            print("Attention : aucune mesure reçue depuis les capteurs ROS pendant la trajectoire.\n")

        if not traj_terminee:
            print("ERREUR : Délai dépassé lors de l'exécution de la trajectoire.")
            return

        if connexion_fermee.is_set() and "data" not in traj_result:
            print("ERREUR : Connexion WebSocket perdue avec le robot pendant la trajectoire.")
            return

        res = traj_result.get("data", {})
        if isinstance(res, dict) and res.get("status", 1) < 0:
            print(f"ERREUR trajectoire (status={res.get('status')}) : {res.get('message', res)}")
            return

        lire_angles(robot, f"Fin de la trajectoire (Retour au Centre) X={xc:.1f} Y={yc:.1f} Z={zc:.1f}")

        # 5. Retour final à la position neutre (hors enregistrement)
        print("Retour à la position neutre (Home)...")
        robot.arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    finally:
        if enregistreur is not None:
            enregistreur.arreter()
        # Stoppe d'abord la boucle de ping, puis laisse NiryoRobot.__del__ se désabonner avant de fermer
        client.should_run = False
        time.sleep(0.15)
        if client.is_connected:
            del robot
            time.sleep(0.1)
        else:
            robot.end()

    # 6. Affichage du graphique 2D (échelle 1:1) avec bouton d'export + question dans le terminal
    if lignes:
        print("Affichage du graphique 2D (échelle 1:1)...")
        csv_exporte = afficher_graphique_2d_avec_export(
            lignes, poses_trajet, info, dossier_export=DOSSIER_EXPORT_CSV, unite_angles=UNITE_ANGLES
        )
        if not csv_exporte:
            rep = input("Voulez-vous enregistrer le tableau CSV ? (o/n) : ").strip().lower()
            if rep in ("o", "oui", "s", "sim", "y", "yes"):
                exporter_tableau_csv(
                    lignes, info, dossier_export=DOSSIER_EXPORT_CSV, unite_angles=UNITE_ANGLES
                )
            else:
                print("Tableau CSV non enregistré.")
    print("Tests terminés.")


if __name__ == "__main__":
    main()

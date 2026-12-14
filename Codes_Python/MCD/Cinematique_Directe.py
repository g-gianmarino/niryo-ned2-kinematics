"""
Contrôle, Mesure Expérimentale et Validation de la Jacobienne ⁰J_E(q) — Niryo Ned 2
===================================================================================
RÉSUMÉ DU FONCTIONNEMENT DE CE PROGRAMME :
  1. POURQUOI NE PAS UTILISER move_joints() ?
     La commande standard move_joints() passe par le planificateur MoveIt!, qui ignore toute
     consigne de vitesse en rad/s et recalcule automatiquement la durée du mouvement.
     Ici, nous générons nous-mêmes la loi horaire q(t), J̇(t) et nous l'envoyons directement au
     contrôleur bas niveau ROS (/niryo_robot_follow_joint_trajectory_controller/command) via roslibpy.
  2. LES 3 MODES CINÉMATIQUES (Profil trapézoïdal avec rampes d'accélération et de freinage) :
       - MODE 1 : Choix de l'ANGLE CIBLE (°) + la VITESSE (rad/s)         --> calcule le TEMPS (s).
       - MODE 2 : Choix de la VITESSE (rad/s) + la DURÉE DU PALIER (s)    --> calcule l'ANGLE FINAL (°).
       - MODE 3 : Choix de l'ANGLE CIBLE (°) + le TEMPS TOTAL (s)         --> calcule la VITESSE (rad/s).
     (Saisie simplifiée : si moins de 6 valeurs sont saisies, les articulations restantes sont complétées par 0.)
  3. MESURE EXPÉRIMENTALE À 50 Hz ET DÉRIVÉE PAR RÉGRESSION QUADRATIQUE LOCALE (LOESS) :
     - Le script conserve 100 % des échantillons natifs de /joint_states (~50 Hz, dt ≈ 0.020 s) sans
       saut de période (ou sous-échantillonne régulièrement si FREQUENCE_MESURE_HZ < 45 Hz).
     - Pour éliminer les sauts artificiels de vitesse (ex: 138 -> 217 mm/s dus aux micro-marches
       du bus moteurs ~33 Hz dérivées sur 0.02 s), J̇(t_k) est calculée par régression quadratique
       locale pondérée (LOESS, fenêtre centrée ±0.18 s) sur les vrais angles q(t) et vrais temps t.
     - La référence ||V||^Niryo est dérivée sur la cadence native de /niryo_robot/robot_state (~5 Hz)
       avant d'être interpolée sur t, évitant les zéros artificiels et pics parasites.
  4. EXPORT CSV (t, q_Ji, qd_Ji, ||V||^J, ||V||^Niryo, % err) ET 3 GRAPHIQUES :
     - Graphiques 1 et 2 : mesures articulaires J et J̇ affichées par points (sans liaison).
     - Graphique 3       : modules ||V||^J, ||V||^Niryo et ||⁰ω_E|| affichés en courbes continues.
  5. RETOUR AUTOMATIQUE À L'ORIGINE (J_i = 0°) ET OPTION SORTIR :
     À la fin de chaque essai sur le robot réel, le bras revient automatiquement en Home [0..0].
"""

import csv
import math
import time
import threading
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Importation du Modèle Cinématique Direct (⁰J_E : ⁰ω_E en haut, ⁰v_E en bas) depuis notre premier script
from Calcul_MCD_0JE_IHM import calculer_mcd_numerique, VMAX_NIRYO_100_RAD_S, VMAX_BASE_200_RAD_S

# ==========================================================================================
# PARAMÈTRES RÉGLABLES : FRÉQUENCE DES MESURES (Hz) ET FENÊTRE DE DÉRIVATION LOCALE (s)
# ==========================================================================================
# Modifiez FREQUENCE_MESURE_HZ pour afficher plus ou moins de points sur les graphiques 1 et 2 :
#   - 50.0 Hz (défaut) : conserve 100 % des mesures natives de /joint_states (dt ≈ 0.020 s régulier)
#   - 20.0 Hz          : 1 mesure réelle toutes les 0.05 s
#   - 10.0 Hz          : 1 mesure réelle toutes les 0.10 s
FREQUENCE_MESURE_HZ = 50.0

# Demi-fenêtre temporelle (en secondes) de la régression quadratique locale (LOESS) pour calculer J̇(t) :
# ±0.18 s (fenêtre totale 0.36 s centrée autour de chaque point t_k -> déphasage nul, exact sur rampes et paliers)
DEMI_FENETRE_DERIVEE_S = 0.18

# Dossier d'export automatique du tableau CSV de validation de la Jacobienne
DOSSIER_EXPORT_CSV = Path(__file__).resolve().parents[2] / "Documentation" / "Visualisation_Calculs" / "MCD"

# Butées angulaires physiques de sécurité de chaque articulation J1..J6 en radians
# (extraites des fichiers officiels steppers_params.yaml et dynamixels_params.yaml)
LIMITES_POS_RAD = [
    (-2.90, 2.90),   # J1 : [-166.1°, +166.1°]
    (-1.83, 0.61),   # J2 : [-104.8°,  +34.9°]
    (-1.34, 1.49),   # J3 : [ -76.7°,  +85.3°]
    (-2.09, 2.08),   # J4 : [-119.7°, +119.1°]
    (-1.91, 1.91),   # J5 : [-109.4°, +109.4°]
    (-2.52, 2.53),   # J6 : [-144.3°, +144.9°]
]

# Accélérations articulaires de confort (en rad/s²) utilisées pour les rampes d'accélération et de freinage
# (~80 % du plafond à 100 % Niryo Studio pour garantir un suivi fluide sans à-coups mécaniques)
ACCEL_CONFORT_RAD_S2 = np.array([0.80, 0.35, 0.80, 1.20, 1.20, 1.20], dtype=float)
# Plafonds d'accélération MoveIt! à 100 % Niryo (joint_limits.yaml * 0.5) et à 200 % (joint_limits.yaml)
ACCEL_MAX_100_RAD_S2 = np.array([1.00, 0.40, 1.00, 1.50, 1.50, 1.50], dtype=float)
ACCEL_MAX_200_RAD_S2 = np.array([2.00, 0.80, 2.00, 3.00, 3.00, 3.00], dtype=float)

# Noms officiels des 6 articulations attendus par le message ROS trajectory_msgs/JointTrajectory
NOMS_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]


# ==========================================================================================
# 1. GÉNÉRATEUR MATHÉMATIQUE DE PROFIL TRAPÉZOÏDAL DE VITESSE ARTICULAIRE (MODES 1, 2 ET 3)
# ==========================================================================================
# Signification des clés du dictionnaire retourné par chaque fonction de profil :
#   - "actif"        : True si l'articulation est en mouvement, False si elle reste immobile
#   - "q0"           : angle initial de l'articulation au départ (en rad)
#   - "q_final"      : angle final où l'articulation s'arrête (en rad)
#   - "signe"        : sens de rotation (+1.0 ou -1.0)
#   - "v_atteinte"   : vitesse de croisière atteinte sur le palier constant (en rad/s, signée)
#   - "a"            : accélération appliquée lors des phases de montée et de freinage (en rad/s²)
#   - "t_acc"        : durée de la phase d'accélération (égale à la durée de freinage) (en s)
#   - "t_const"      : durée du palier à vitesse constante (en s)
#   - "t_total"      : durée totale du mouvement = 2 * t_acc + t_const (en s)
#   - "triangulaire" : True si le déplacement angulaire est trop court pour atteindre un palier (t_const = 0)

def profil_1_axe_mode_angle_vitesse(q0, q_cible, v_des_abs, a_max):                     #angulo + velocidade
    """
    MODE 1 : Entrées = Angle cible (q_cible) + Vitesse souhaitée (v_des_abs)
             Sortie  = Calcule automatiquement les durées des phases (t_acc, t_const, t_total).
    """
    delta = q_cible - q0   # Déplacement angulaire signé ΔJ (en rad)
    dist = abs(delta)      # Distance angulaire totale à parcourir D = |ΔJ| (en rad)
    if dist < 1e-5 or v_des_abs <= 1e-5:
        return {
            "actif": False,
            "q0": q0,
            "q_final": q0,
            "signe": 0.0,
            "v_atteinte": 0.0,
            "a": a_max,
            "t_acc": 0.0,
            "t_const": 0.0,
            "t_total": 0.0,
            "triangulaire": False,
        }

    signe = 1.0 if delta >= 0.0 else -1.0
    v = abs(v_des_abs)
    # Distance angulaire minimale nécessaire pour accélérer de 0 à v puis freiner de v à 0 :
    # d_acc + d_frein = (1/2)*a*(v/a)² + (1/2)*a*(v/a)² = v² / a
    dist_min_trapeze = (v ** 2) / a_max

    if dist >= dist_min_trapeze:
        # Cas A — Profil trapézoïdal complet : l'angle est suffisant pour atteindre la vitesse v
        t_acc = v / a_max                  # Durée d'accélération : t_acc = v / a
        d_acc = 0.5 * a_max * (t_acc ** 2) # Angle parcouru pendant l'accélération : d_acc = (1/2) * a * t_acc²
        d_const = dist - 2.0 * d_acc       # Angle restant pour le palier à vitesse constante
        t_const = d_const / v              # Durée du palier à vitesse constante : t_const = d_const / v
        v_atteinte = v
        triangulaire = False
    else:
        # Cas B — Profil triangulaire : déplacement trop court pour atteindre la vitesse v demandée !
        # Le moteur accélère jusqu'à la moitié du parcours (dist/2 = 0.5 * a * t_acc²) puis freine aussitôt.
        t_acc = math.sqrt(dist / a_max)
        t_const = 0.0
        v_atteinte = a_max * t_acc         # Vitesse crête atteinte à mi-parcours
        triangulaire = True

    return {
        "actif": True,
        "q0": q0,
        "q_final": q_cible,
        "signe": signe,
        "v_atteinte": signe * v_atteinte,
        "a": a_max,
        "t_acc": t_acc,
        "t_const": t_const,
        "t_total": 2.0 * t_acc + t_const,
        "triangulaire": triangulaire,
    }


def profil_1_axe_mode_vitesse_temps(q0, v_des_signee, t_const, a_max):                      #velocidade + tempo
    """
    MODE 2 : Entrées = Vitesse souhaitée signée (v_des_signee, en rad/s) + Durée du palier constant (t_const, en s)
             Sortie  = Calcule automatiquement l'ANGLE FINAL (q_final) où l'articulation s'arrêtera !
    """
    if abs(v_des_signee) <= 1e-5 or t_const < 0.0:
        return {
            "actif": False,
            "q0": q0,
            "q_final": q0,
            "signe": 0.0,
            "v_atteinte": 0.0,
            "a": a_max,
            "t_acc": 0.0,
            "t_const": 0.0,
            "t_total": 0.0,
            "triangulaire": False,
        }

    signe = 1.0 if v_des_signee >= 0.0 else -1.0
    v = abs(v_des_signee)
    t_acc = v / a_max                      # Durée de montée en vitesse (et de freinage) : t_acc = v / a
    d_acc = 0.5 * a_max * (t_acc ** 2)     # Angle parcouru pendant la montée (égal à celui du freinage)
    d_const = v * t_const                  # Angle parcouru pendant le palier constant : d_const = v * t_const
    dist_totale = 2.0 * d_acc + d_const    # Distance angulaire totale = montée + palier + freinage
    q_final = q0 + signe * dist_totale     # Angle final atteint à l'arrêt (en radians)

    return {
        "actif": True,
        "q0": q0,
        "q_final": q_final,
        "signe": signe,
        "v_atteinte": v_des_signee,
        "a": a_max,
        "t_acc": t_acc,
        "t_const": t_const,
        "t_total": 2.0 * t_acc + t_const,
        "triangulaire": False,
    }


def profil_1_axe_mode_angle_temps(indice_joint, q0, q_cible, t_total_desire, a_confort):                #angulo + tempo
    """
    MODE 3 : Entrées = Angle cible (q_cible) + Temps TOTAL souhaité (t_total_desire, en s)
             Sortie  = Calcule automatiquement la VITESSE DE PALIER J̇ (en rad/s) !
    Équation de l'aire sous le trapèze de vitesse :
        Distance D = v * T - v² / a   ==>   v² - (a*T)*v + a*D = 0 (Équation du 2nd degré en v)
        Racine physiquement valide (telle que t_acc = v/a <= T/2) :
        v = (a*T - sqrt((a*T)² - 4*a*D)) / 2
    """
    delta = q_cible - q0
    dist = abs(delta)
    if dist < 1e-5:
        return {
            "actif": False,
            "q0": q0,
            "q_final": q0,
            "signe": 0.0,
            "v_atteinte": 0.0,
            "a": a_confort,
            "t_acc": 0.0,
            "t_const": 0.0,
            "t_total": 0.0,
            "triangulaire": False,
        }

    if t_total_desire <= 1e-3:
        raise ValueError("Le temps total souhaité doit être strictement positif (> 0 s).")

    signe = 1.0 if delta >= 0.0 else -1.0
    a = a_confort
    # Discriminant Δ de l'équation du second degré : Δ = (a*T)² - 4*a*D
    discriminant = (a * t_total_desire) ** 2 - 4.0 * a * dist

    # Si Δ < 0, l'accélération de confort 'a_confort' est insuffisante pour parcourir 'dist' en 't_total_desire'.
    # On calcule alors l'accélération minimale requise (profil triangulaire) dans la limite physique du moteur.
    if discriminant < 0.0:
        a_requis = (4.0 * dist) / (t_total_desire ** 2)
        a_plafond = ACCEL_MAX_200_RAD_S2[indice_joint]
        v_plafond = VMAX_BASE_200_RAD_S[indice_joint]
        if a_requis > a_plafond:
            # Calcul du temps minimal physiquement réalisable par le moteur de cette articulation
            if dist >= (v_plafond ** 2) / a_plafond:
                t_min = (dist / v_plafond) + (v_plafond / a_plafond)
            else:
                t_min = 2.0 * math.sqrt(dist / a_plafond)
            raise ValueError(
                f"Temps trop court pour J{indice_joint+1} ({math.degrees(dist):.1f}° en {t_total_desire:.2f} s) ! "
                f"Temps minimal physique du moteur = {t_min:.2f} s."
            )
        a = a_requis
        v = 0.5 * a * t_total_desire
        t_acc = 0.5 * t_total_desire
        t_const = 0.0
        triangulaire = True
    else:
        # Résolution de l'équation du second degré donnant la vitesse de palier v (en rad/s)
        v = 0.5 * (a * t_total_desire - math.sqrt(discriminant))
        t_acc = v / a
        t_const = max(0.0, t_total_desire - 2.0 * t_acc)
        triangulaire = (t_const < 1e-4)

    # Vérification que la vitesse v calculée ne dépasse pas la vitesse maximale physique du moteur
    v_plafond = VMAX_BASE_200_RAD_S[indice_joint]
    if v > v_plafond + 1e-4:
        a_plafond = ACCEL_MAX_200_RAD_S2[indice_joint]
        t_min = (dist / v_plafond) + (v_plafond / a_plafond)
        raise ValueError(
            f"La vitesse calculée pour J{indice_joint+1} ({v:.3f} rad/s) dépasse la limite max du moteur "
            f"({v_plafond:.3f} rad/s) ! Augmentez le temps (minimum ≈ {t_min:.2f} s)."
        )

    return {
        "actif": True,
        "q0": q0,
        "q_final": q_cible,
        "signe": signe,
        "v_atteinte": signe * v,
        "a": a,
        "t_acc": t_acc,
        "t_const": t_const,
        "t_total": t_total_desire,
        "triangulaire": triangulaire,
    }


def evaluer_profil_a_instant_t(p, t):                           #posicao e velocidade
    """
    Évalue la position articulaire exacte q(t) [rad] et la vitesse articulaire J̇(t) [rad/s]
    d'une articulation à l'instant 't' (en secondes), selon les 3 phases du trapèze :
      - Phase 1 (0 <= t <= t_acc)             : Accélération constante (position parabolique, vitesse linéaire)
      - Phase 2 (t_acc < t <= t_acc + t_const): Palier à vitesse constante (position linéaire, J̇ = constante)
      - Phase 3 (t > t_acc + t_const)         : Freinage constant jusqu'à l'arrêt complet en q_final avec J̇ = 0
    """
    if not p["actif"] or t <= 0.0:
        return p["q0"], 0.0

    t_acc = p["t_acc"]
    t_const = p["t_const"]
    t_total = p["t_total"]
    s = p["signe"]
    a = p["a"]
    v_abs = abs(p["v_atteinte"])

    if t >= t_total:
        return p["q_final"], 0.0

    if t <= t_acc:
        # Phase 1 : Accélération uniforme (q = q0 + 1/2 * a * t² ; J̇ = a * t)
        q = p["q0"] + s * 0.5 * a * (t ** 2)
        qd = s * a * t
    elif t <= t_acc + t_const:
        # Phase 2 : Palier à VITESSE CONSTANTE EXACTE (q = q_fin_acc + v * Δt ; J̇ = v)
        dt = t - t_acc
        d_acc = 0.5 * a * (t_acc ** 2)
        q = p["q0"] + s * (d_acc + v_abs * dt)
        qd = s * v_abs
    else:
        # Phase 3 : Freinage uniforme jusqu'à l'arrêt en q_final (en fonction du temps restant dt_restant = t_total - t)
        dt_restant = t_total - t
        q = p["q_final"] - s * 0.5 * a * (dt_restant ** 2)
        qd = s * a * dt_restant

    return q, qd


def construire_trajectoire_6_axes(profils, dt=0.05, delai_depart=0.08):
    """
    Échantillonne (discrétise) les 6 profils trapézoïdaux toutes les dt = 0.05 s (fréquence de 20 Hz)
    afin de construire la liste de points attendue par le contrôleur ROS (JointTrajectoryPoint).
      - dt = 0.05 s          : pas de temps entre deux points consécutifs envoyés au contrôleur
      - delai_depart = 0.08 s: légère marge initiale ajoutée à time_from_start pour laisser le temps
                               au message de transiter par le câble Ethernet sans que le 1er point n'expire.
    """
    # 1. Vérification de sécurité : contrôle que l'angle final de chaque axe respecte les butées physiques
    for i, p in enumerate(profils):
        q_min, q_max = LIMITES_POS_RAD[i]
        if not (q_min <= p["q_final"] <= q_max):
            raise ValueError(
                f"Sécurité : l'angle final calculé pour J{i+1} vaut {math.degrees(p['q_final']):.2f}° "
                f"({p['q_final']:.3f} rad), hors des limites [{math.degrees(q_min):.1f}°, {math.degrees(q_max):.1f}°] !"
            )

    duree_max = max(p["t_total"] for p in profils)
    if duree_max <= 1e-4:
        raise ValueError("Aucun mouvement à exécuter (toutes les vitesses ou distances sont nulles).")

    # 2. Création du vecteur des instants d'échantillonnage [0.00, 0.05, 0.10, ..., duree_max]
    nb_pas = int(math.ceil(duree_max / dt)) + 1
    instants = np.linspace(0.0, nb_pas * dt, nb_pas + 1)

    q_traj = np.zeros((len(instants), 6), dtype=float)   # Matrice (N x 6) des positions de consigne (en rad)
    qd_traj = np.zeros((len(instants), 6), dtype=float)  # Matrice (N x 6) des vitesses de consigne (en rad/s)
    points_ros = []                                      # Liste de dictionnaires au format ROS JointTrajectoryPoint

    # 3. Évaluation de q(t) et J̇(t) à chaque instant k et pour chaque articulation i = 0..5
    for k, t in enumerate(instants):
        for i in range(6):
            q_traj[k, i], qd_traj[k, i] = evaluer_profil_a_instant_t(profils[i], t)

        # Conversion de l'instant t_ros en secondes entières (secs) et nanosecondes (nsecs) pour ROS
        t_ros = t + delai_depart
        secs = int(t_ros)
        nsecs = int(round((t_ros - secs) * 1e9))
        points_ros.append({                             #Lista Posicoes
            "positions": q_traj[k].tolist(),
            "velocities": qd_traj[k].tolist(),
            "time_from_start": {"secs": secs, "nsecs": nsecs},
        })

    return instants, q_traj, qd_traj, points_ros, duree_max


# ==========================================================================================
# 2. ÉCHANTILLONNAGE RÉGULIER ET DÉRIVÉE PAR RÉGRESSION QUADRATIQUE LOCALE (LOESS)
# ==========================================================================================

def echantillonner_mesures_reelles(t_arr, q_arr, freq_hz=FREQUENCE_MESURE_HZ):
    """
    Sélectionne des mesures réelles brutes issues des encodeurs sans sauter de période à cause
    d'un léger jitter d'horloge (ex: 0.0199 s au lieu de 0.0200 s à 50 Hz) :
      - Si freq_hz est proche ou supérieure à la cadence native (~50 Hz), conserve 100 % des points !
      - Sinon (ex: 10 Hz, 20 Hz), choisit le point réel le plus proche de chaque instant de la
        grille régulière [0, dt_cible, 2*dt_cible, ...].
    """
    t_arr = np.asarray(t_arr, dtype=float)
    q_arr = np.asarray(q_arr, dtype=float)
    n = len(t_arr)
    if freq_hz is None or freq_hz <= 0.0 or n < 3:
        return t_arr, q_arr, np.arange(n, dtype=int)

    dt_natif = float(np.median(np.diff(t_arr)))
    dt_cible = 1.0 / float(freq_hz)

    # À 50 Hz (ou plus), on garde TOUTES les mesures natives de /joint_states sans aucun trou de 0.04 s !
    if dt_cible <= 1.15 * dt_natif:
        idx_arr = np.arange(n, dtype=int)
        return t_arr, q_arr, idx_arr

    # Sous-échantillonnage régulier : pour chaque instant idéal k*dt_cible, prend la mesure réelle la plus proche
    t_cibles = np.arange(t_arr[0], t_arr[-1] + 0.5 * dt_natif, dt_cible)
    indices = []
    for tc in t_cibles:
        pos = int(np.searchsorted(t_arr, tc))
        if pos == 0:
            idx = 0
        elif pos >= n:
            idx = n - 1
        else:
            idx = pos if abs(t_arr[pos] - tc) < abs(t_arr[pos - 1] - tc) else pos - 1
        if not indices or idx != indices[-1]:
            indices.append(idx)

    idx_arr = np.asarray(indices, dtype=int)
    return t_arr[idx_arr], q_arr[idx_arr], idx_arr


def deriver_par_regression_locale(t_arr, y_arr, demi_fenetre_s=DEMI_FENETRE_DERIVEE_S):
    """
    Calcule la dérivée temporelle dy/dt à chaque instant réel t_k par régression polynomiale
    quadratique locale pondérée (LOESS — degré 2, poids tricubiques centrés sur t_k) :
        y(t) ≈ c0 + c1*(t - t_k) + c2*(t - t_k)²   ==>   dy/dt(t_k) = c1
    Avantages majeurs par rapport à np.gradient sur ±0.02 s :
      1. Utilise les vrais horodatages t_k (même avec léger jitter d'horloge).
      2. Exact aussi bien sur les rampes paraboliques (degré 2) que sur les paliers (degré 1),
         avec un déphasage nul (fenêtre centrée) et sans aucune moyenne artificielle sur la vitesse.
      3. Supprime les sauts impossibles de vitesse (ex: 138 -> 217 mm/s) dus aux micro-marches
         des encodeurs (~33 Hz) dérivées sur un pas trop court de 0.02 s.
    """
    t = np.asarray(t_arr, dtype=float)
    y = np.asarray(y_arr, dtype=float)
    est_1d = (y.ndim == 1)
    y_2d = y[:, None] if est_1d else y
    n, nb_cols = y_2d.shape
    if n < 3:
        out = np.gradient(y_2d, t, axis=0) if n == 2 else np.zeros_like(y_2d)
        return out[:, 0] if est_1d else out

    derivee = np.zeros_like(y_2d)
    for k in range(n):
        tk = t[k]
        mask = np.abs(t - tk) <= demi_fenetre_s
        if int(np.sum(mask)) < 5:
            idx = np.argsort(np.abs(t - tk))[:min(5, n)]
            tw = t[idx] - tk
            yw = y_2d[idx]
        else:
            tw = t[mask] - tk
            yw = y_2d[mask]

        deg = 2 if len(tw) >= 5 else 1
        h = max(float(np.max(np.abs(tw))), 1e-6)
        u = np.abs(tw) / (1.05 * h)
        poids = (1.0 - u ** 3) ** 3  # Poids tricubique LOESS (s'annule en douceur aux bords de fenêtre)
        sqrt_w = np.sqrt(np.maximum(poids, 1e-12))

        # Résolution vectorisée simultanée pour toutes les colonnes (6 articulations d'un coup)
        coeffs = np.polyfit(tw, yw, deg=deg, w=sqrt_w)
        derivee[k, :] = coeffs[-2, :]  # Coefficient c1 = dérivée exacte en t = t_k

    return derivee[:, 0] if est_1d else derivee


# ==========================================================================================
# 3. EXÉCUTION SUR LE ROBOT RÉEL ET MESURE (/joint_states + /niryo_robot/robot_state)
# ==========================================================================================

def executer_et_mesurer_sur_robot(ip_robot, profils, points_ros, duree_max, freq_mesure_hz=FREQUENCE_MESURE_HZ):
    """
    Établit la connexion avec le Niryo Ned 2, publie la trajectoire directement sur le contrôleur
    ROS bas niveau et enregistre simultanément :
      1. /joint_states (50 Hz)            : positions réelles des 6 encodeurs + horloge Raspberry Pi
      2. /niryo_robot/robot_state         : position TCP [x, y, z] et tcp_speed publiés par le robot
    Retient ensuite les mesures réelles à la cadence réglable freq_mesure_hz et calcule dJ/dt.
    """
    import roslibpy
    from pyniryo2 import NiryoRobot

    print(f"\nConnexion au Niryo Ned 2 sur {ip_robot}...")
    robot = NiryoRobot(ip_robot)
    client = robot.client
    client.on("close", lambda *_: setattr(client, "should_run", False))
    sub_js = None
    sub_rs = None
    traj_pub = None

    # Listes stockant les échantillons bruts de /joint_states et /niryo_robot/robot_state
    mesures_t = []                            # Horloge interne du Raspberry Pi (en s)
    mesures_t_pc_js = []                      # Horloge PC de réception pour recaler /robot_state
    mesures_q = []                            # Angles réels [J1..J6] lus sur les encodeurs (en rad)

    mesures_t_pc_rs = []                      # Horloge PC de réception de /niryo_robot/robot_state
    mesures_pos_rs_mm = []                    # Position TCP [x, y, z] publiée par le Niryo (en mm)
    mesures_tcp_speed_mm_s = []               # Norme tcp_speed publiée par le Niryo (en mm/s)

    verrou = threading.Lock()                 # Verrou (Lock) protégeant l'écriture concurrente en mémoire
    enregistrement_actif = threading.Event()  # Drapeau (Event) démarrant et arrêtant l'acquisition

    def callback_joint_states(msg):
        """
        Appelée automatiquement (~50 Hz) à chaque publication sur /joint_states.
        """
        if not enregistrement_actif.is_set():
            return
        t_pc = time.perf_counter()
        stamp = msg["header"]["stamp"]
        t_horloge_robot = float(stamp["secs"]) + float(stamp["nsecs"]) * 1e-9
        pos = [float(x) for x in msg["position"][:6]]
        with verrou:
            mesures_t.append(t_horloge_robot)
            mesures_t_pc_js.append(t_pc)
            mesures_q.append(pos)

    def callback_robot_state(msg):
        """
        Appelée automatiquement à chaque publication sur /niryo_robot/robot_state.
        Récupère la position cartésienne TCP (en mm) et la norme tcp_speed (en mm/s).
        """
        if not enregistrement_actif.is_set():
            return
        t_pc = time.perf_counter()
        p = msg.get("position", {})
        pos_mm = [
            float(p.get("x", 0.0)) * 1000.0,
            float(p.get("y", 0.0)) * 1000.0,
            float(p.get("z", 0.0)) * 1000.0,
        ]
        tcp_spd = msg.get("tcp_speed", None)
        tcp_spd_mm_s = float(tcp_spd) * 1000.0 if tcp_spd is not None else float("nan")
        with verrou:
            mesures_t_pc_rs.append(t_pc)
            mesures_pos_rs_mm.append(pos_mm)
            mesures_tcp_speed_mm_s.append(tcp_spd_mm_s)

    try:
        robot.arm.set_learning_mode(False)  # Active l'asservissement des moteurs (désactive le Learning Mode)

        # Libération des registres matériels de vitesse des moteurs (VEL_PROFILE) :
        besoin_mode_200 = any(abs(profils[i]["v_atteinte"]) > VMAX_NIRYO_100_RAD_S[i] + 1e-4 for i in range(6))
        if besoin_mode_200:
            print("[!] Vitesse supérieure au plafond 100 % détectée : activation du plafond 200 % via service ROS...")
            srv = roslibpy.Service(
                client,
                "/niryo_robot_arm_commander/set_max_velocity_scaling_factor",
                "niryo_robot_msgs/SetInt",
            )
            srv.call(roslibpy.ServiceRequest({"value": 200}))
        else:
            robot.arm.set_arm_max_velocity(100)

        time.sleep(0.2)

        # Abonnements sur /joint_states et /niryo_robot/robot_state + éditeur sur le contrôleur de trajectoire
        sub_js = roslibpy.Topic(client, "/joint_states", "sensor_msgs/JointState")
        sub_rs = roslibpy.Topic(client, "/niryo_robot/robot_state", "niryo_robot_msgs/RobotState")
        traj_pub = roslibpy.Topic(                  #Abre canal com ROS
            client,
            "/niryo_robot_follow_joint_trajectory_controller/command",
            "trajectory_msgs/JointTrajectory",
        )
        traj_pub.advertise()
        sub_js.subscribe(callback_joint_states)
        sub_rs.subscribe(callback_robot_state)
        time.sleep(0.25)

        # Démarrage de l'acquisition et envoi immédiat de la trajectoire (header.stamp = 0)
        enregistrement_actif.set()

        msg_traj = roslibpy.Message({                               #Trajetoria enviada para ROS
            "header": {"stamp": {"secs": 0, "nsecs": 0}},
            "joint_names": NOMS_JOINTS,
            "points": points_ros,
        })
        print(f"Envoi de la trajectoire ({len(points_ros)} points, durée = {duree_max:.2f} s)...")
        traj_pub.publish(msg_traj)

        # Attente de la fin du mouvement + 0.5 s de marge de stabilisation, puis arrêt de l'enregistrement
        time.sleep(duree_max + 0.5)
    finally:
        enregistrement_actif.clear()
        client.should_run = False
        time.sleep(0.15)
        if client.is_connected:
            for topic in (sub_js, sub_rs):
                if topic is not None:
                    try:
                        topic.unsubscribe()
                    except Exception:
                        pass
            if traj_pub is not None:
                try:
                    traj_pub.unadvertise()
                except Exception:
                    pass
            # Laisse NiryoRobot.__del__ se désabonner proprement AVANT d'appeler sendClose()
            del robot
            time.sleep(0.1)
        else:
            robot.end()

    # Conversion des listes /joint_states en tableaux NumPy
    t_50 = np.asarray(mesures_t, dtype=float)
    t_pc_js_50 = np.asarray(mesures_t_pc_js, dtype=float)
    q_50 = np.asarray(mesures_q, dtype=float)
    if len(t_50) < 5:
        raise RuntimeError("Pas assez d'échantillons reçus depuis /joint_states.")

    # Recalage de l'origine des temps à t = 0.0 s et suppression d'éventuels doublons d'horodatage
    t_50 = t_50 - t_50[0]
    masque_unique = np.concatenate(([True], np.diff(t_50) > 1e-6))
    t_50 = t_50[masque_unique]
    t_pc_js_50 = t_pc_js_50[masque_unique]
    q_50 = q_50[masque_unique]

    # CALCUL DE LA VITESSE ARTICULAIRE J̇_mes(t) PAR RÉGRESSION QUADRATIQUE LOCALE (LOESS ±0.18 s)
    # SUR LES 100 % D'ÉCHANTILLONS NATIFS DE /joint_states, PUIS SÉLECTION À FREQUENCE_MESURE_HZ :
    # (À 50 Hz, 100 % des points natifs sont conservés sans aucun trou de 0.04 s !)
    qd_50 = deriver_par_regression_locale(t_50, q_50, demi_fenetre_s=DEMI_FENETRE_DERIVEE_S)
    t_ech, q_ech, idx_ech = echantillonner_mesures_reelles(t_50, q_50, freq_hz=freq_mesure_hz)
    qd_ech = qd_50[idx_ech]

    # RECONSTRUCTION DE LA VITESSE CARTÉSIENNE ||V||^Niryo SUR LA CADENCE NATIVE DE /niryo_robot/robot_state (~5 Hz) :
    # IMPORTANT : /niryo_robot/robot_state publie à ~5 Hz (toutes les ~0.20 s). On calcule donc
    # dP_TCP/dt D'ABORD sur ses propres instants natifs t_rs, puis on interpole la vitesse sur t_ech
    # (cela supprime définitivement les faux zéros 0.000 et les pics artificiels à 1000 mm/s !).
    v_niryo_mm_s = None
    pos_niryo_0_mm = None
    source_niryo = "indisponible"

    if len(mesures_t_pc_rs) >= 5:
        t_pc_rs_arr = np.asarray(mesures_t_pc_rs, dtype=float)
        pos_rs_arr = np.asarray(mesures_pos_rs_mm, dtype=float)
        tcp_spd_arr = np.asarray(mesures_tcp_speed_mm_s, dtype=float)

        decalage_pc_robot = float(np.median(t_pc_js_50 - t_50))
        t_rs = t_pc_rs_arr - decalage_pc_robot

        masque_rs = np.concatenate(([True], np.diff(t_rs) > 1e-6))
        t_rs = t_rs[masque_rs]
        pos_rs_arr = pos_rs_arr[masque_rs]
        tcp_spd_arr = tcp_spd_arr[masque_rs]
        pos_niryo_0_mm = pos_rs_arr[0].copy()

        deplacement_rs = float(np.max(np.linalg.norm(pos_rs_arr - pos_rs_arr[0], axis=1)))
        if deplacement_rs > 0.5 and len(t_rs) >= 3:
            # Dérivée centrée directement sur les vraies mises à jour de /niryo_robot/robot_state (~5 Hz)
            v_xyz_rs_natif = np.gradient(pos_rs_arr, t_rs, axis=0)
            v_rs_natif = np.linalg.norm(v_xyz_rs_natif, axis=1)
            v_niryo_mm_s = np.interp(t_ech, t_rs, v_rs_natif)
            f_rs_eff = 1.0 / max(float(np.median(np.diff(t_rs))), 1e-3)
            source_niryo = f"||dP_TCP/dt|| (/niryo_robot/robot_state natif ~{f_rs_eff:.1f} Hz)"
        elif np.any(np.isfinite(tcp_spd_arr)) and float(np.nanmax(tcp_spd_arr)) > 1.0:
            v_rs_natif = np.nan_to_num(tcp_spd_arr, nan=0.0)
            v_niryo_mm_s = np.interp(t_ech, t_rs, v_rs_natif)
            source_niryo = "tcp_speed (/niryo_robot/robot_state)"

    return t_ech, q_ech, qd_ech, v_niryo_mm_s, pos_niryo_0_mm, source_niryo


def lire_posture_initiale(ip_robot):
    """
    Lit les 6 angles actuels sur les encodeurs du Niryo Ned 2 et ferme la connexion proprement
    (sans déclencher autobahn.exception.Disconnected sur un protocole déjà fermé).
    """
    from pyniryo2 import NiryoRobot

    r_tmp = NiryoRobot(ip_robot)
    client = r_tmp.client
    client.on("close", lambda *_: setattr(client, "should_run", False))
    try:
        return list(r_tmp.arm.get_joints())
    finally:
        client.should_run = False
        time.sleep(0.15)
        if client.is_connected:
            del r_tmp
            time.sleep(0.1)
        else:
            r_tmp.end()


def retourner_origine(ip_robot):
    """
    Ramène automatiquement le Niryo Ned 2 à la position d'origine (Home : J1..J6 = 0°).
    """
    from pyniryo2 import NiryoRobot

    print("\nRetour automatique à la position d'origine (Home : J1..J6 = 0°)...")
    r_home = NiryoRobot(ip_robot)
    client = r_home.client
    client.on("close", lambda *_: setattr(client, "should_run", False))
    try:
        r_home.arm.set_learning_mode(False)
        r_home.arm.set_arm_max_velocity(100)
        r_home.arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        print("Robot revenu à la position d'origine [0°, 0°, 0°, 0°, 0°, 0°].")
    finally:
        # Stoppe d'abord le ping interne, puis laisse NiryoRobot.__del__ se désabonner AVANT sendClose()
        client.should_run = False
        time.sleep(0.15)
        if client.is_connected:
            del r_home
            time.sleep(0.1)
        else:
            r_home.end()


# ==========================================================================================
# 4. TABLEAU CSV (t, q_Ji, qd_Ji, ||V||^J, ||V||^Niryo, % err) ET 3 GRAPHIQUES
# ==========================================================================================

def construire_et_exporter_tableau_validation(
    t_ref,
    q_ref,
    qd_ref,
    profils=None,
    v_niryo_mm_s=None,
    pos_niryo_0_mm=None,
    source_niryo="MGD numérique (simulation)",
    freq_mesure_hz=FREQUENCE_MESURE_HZ,
    chemin_csv=None,
):
    """
    Calcule à chaque instant réel t_k retenu :
      - Les positions q_Ji (° et rad) et vitesses qd_Ji (rad/s) pour chaque articulation active J_i
      - ||V||^J = ||⁰J_v(q) · J̇|| (mm/s) et ||⁰ω_E|| = ||⁰J_ω(q) · J̇|| (rad/s)
      - ||V||^Niryo (issu de /niryo_robot/robot_state en mode réel, ou ||dP_MGD/dt|| en simulation)
      - % err = | ||V||^J - ||V||^Niryo | / ||V||^Niryo * 100  (instants actifs >= 5 mm/s)
    Affiche un tableau clair dans le terminal et exporte TOUTES les lignes en CSV (séparateur ';').
    """
    n = len(t_ref)
    pos_mgd_mm = np.zeros((n, 3), dtype=float)
    norme_v_jac = np.zeros(n, dtype=float)
    norme_w_jac = np.zeros(n, dtype=float)

    for k in range(n):
        angles_deg_k = [math.degrees(val) for val in q_ref[k]]
        res_k = calculer_mcd_numerique(angles_deg_k, qd_ref[k])
        pos_mgd_mm[k] = res_k["pos_mm"]
        norme_v_jac[k] = float(np.linalg.norm(res_k["v_mm_s"]))
        norme_w_jac[k] = float(np.linalg.norm(res_k["w_rad_s"]))

    # Identification des articulations actives (ex: [0] pour J1 seule, [0, 2] pour J1 et J3)
    if profils is not None:
        indices_actifs = [i for i, p in enumerate(profils) if p.get("actif")]
    else:
        indices_actifs = []
    if not indices_actifs:
        indices_actifs = list(range(6))

    # Vérification de cohérence du point de référence TCP à t = 0 (pince L6 = 113.5 mm vs tool_link)
    if pos_niryo_0_mm is not None:
        ecart_tcp_0 = float(np.linalg.norm(pos_mgd_mm[0] - pos_niryo_0_mm))
        print(
            f"\n[Vérification TCP à t=0] MGD(q0) = [{pos_mgd_mm[0,0]:.1f}, {pos_mgd_mm[0,1]:.1f}, {pos_mgd_mm[0,2]:.1f}] mm  |  "
            f"Niryo = [{pos_niryo_0_mm[0]:.1f}, {pos_niryo_0_mm[1]:.1f}, {pos_niryo_0_mm[2]:.1f}] mm  "
            f"(écart = {ecart_tcp_0:.1f} mm)"
        )
        if ecart_tcp_0 > 15.0:
            print(
                "[!] ATTENTION : écart > 15 mm entre notre MGD (pointe de pince L6 = 113.5 mm) et /niryo_robot/robot_state !\n"
                "    Vérifiez que l'outil (Pince / TCP) est bien activé dans Niryo Studio, sinon ||V||^Niryo\n"
                "    mesure la bride 'tool_link' au lieu du bout de la pince E (ce qui fausse % err)."
            )

    # Référence ||V||^Niryo : en mode réel, utilise la mesure du robot ; en simulation, dérive le MGD
    mode_ref_reel = v_niryo_mm_s is not None
    if mode_ref_reel:
        norme_v_ref = np.asarray(v_niryo_mm_s, dtype=float)
        nom_col_ref = "||V||^Niryo"
    else:
        v_mgd_num = np.gradient(pos_mgd_mm, t_ref, axis=0)
        norme_v_ref = np.linalg.norm(v_mgd_num, axis=1)
        nom_col_ref = "||V||^MGDnum"

    # Erreur relative en pourcentage sur les instants actifs (>= 5 mm/s pour éviter 0/0)
    err_pct = np.full(n, np.nan, dtype=float)
    masque_actif = norme_v_ref >= 5.0
    err_pct[masque_actif] = (
        np.abs(norme_v_jac[masque_actif] - norme_v_ref[masque_actif])
        / norme_v_ref[masque_actif]
        * 100.0
    )

    # Export CSV complet au format Excel français/brésilien (séparateur ';')
    # Colonnes : t (s) ; q_Ji (deg) ; q_Ji (rad) ; qd_Ji (rad/s) [pour chaque Ji actif] ; ||V||^J ; ||V||^Niryo ; % err
    if chemin_csv is None:
        DOSSIER_EXPORT_CSV.mkdir(parents=True, exist_ok=True)
        horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
        chemin_csv = DOSSIER_EXPORT_CSV / f"Validation_Jacobienne_{horodatage}.csv"
    else:
        chemin_csv = Path(chemin_csv)
        chemin_csv.parent.mkdir(parents=True, exist_ok=True)

    entetes_csv = ["t (s)"]
    for i in indices_actifs:
        entetes_csv.extend([f"q_J{i+1} (deg)", f"q_J{i+1} (rad)", f"qd_J{i+1} (rad/s)"])
    entetes_csv.extend(["||V||^J (mm/s)", f"{nom_col_ref} (mm/s)", "% err"])

    with open(chemin_csv, mode="w", newline="", encoding="utf-8-sig") as f_csv:
        writer = csv.writer(f_csv, delimiter=";")
        writer.writerow(entetes_csv)
        for k in range(n):
            ligne = [f"{t_ref[k]:.4f}"]
            for i in indices_actifs:
                ligne.extend([
                    f"{math.degrees(q_ref[k, i]):.3f}",
                    f"{q_ref[k, i]:.5f}",
                    f"{qd_ref[k, i]:.5f}",
                ])
            err_str = f"{err_pct[k]:.2f}" if np.isfinite(err_pct[k]) else ""
            ligne.extend([
                f"{norme_v_jac[k]:.3f}",
                f"{norme_v_ref[k]:.3f}",
                err_str,
            ])
            writer.writerow(ligne)

    # Affichage dans le terminal : affiche TOUS les points si <= 40 lignes, sinon 1 ligne toutes les ~0.10 s
    dt_moy = float(np.median(np.diff(t_ref))) if n > 1 else 0.02
    pas_aff = 1 if n <= 40 else max(1, int(round(0.10 / max(dt_moy, 1e-3))))
    joints_txt = ", ".join(f"J{i+1}" for i in indices_actifs)

    entetes_term = [f"{'t (s)':>7}"]
    for i in indices_actifs:
        entetes_term.append(f"{f'q_J{i+1} (°)':>9}")
        entetes_term.append(f"{f'qd_J{i+1}':>9}")
    entetes_term.extend([f"{'||V||^J':>9}", f"{nom_col_ref:>12}", f"{'% err':>7}"])
    ligne_entete = " | ".join(entetes_term)
    sep = "-" * len(ligne_entete)

    print("\n" + "=" * max(len(ligne_entete), 80))
    print(f" TABLEAU DE MESURES ({joints_txt}) — {n} pts à {freq_mesure_hz:g} Hz (dt≈{dt_moy:.4f} s) | {source_niryo}")
    print("=" * max(len(ligne_entete), 80))
    print(ligne_entete)
    print(sep)
    for k in range(0, n, pas_aff):
        cols = [f"{t_ref[k]:7.3f}"]
        for i in indices_actifs:
            cols.append(f"{math.degrees(q_ref[k, i]):9.3f}")
            cols.append(f"{qd_ref[k, i]:9.4f}")
        err_txt = f"{err_pct[k]:6.2f}%" if np.isfinite(err_pct[k]) else "    ---"
        cols.extend([f"{norme_v_jac[k]:9.2f}", f"{norme_v_ref[k]:12.2f}", err_txt])
        print(" | ".join(cols))
    print(sep)

    if np.any(masque_actif):
        print(
            f" ▸ Erreur relative (||V||^J vs {nom_col_ref}, mouvement actif ≥ 5 mm/s) : "
            f"Moyenne = {float(np.nanmean(err_pct)):.2f} %  |  Médiane = {float(np.nanmedian(err_pct)):.2f} %"
        )
    print(f" ▸ Tableau complet ({n} lignes) exporté dans : {chemin_csv}")

    return {
        "norme_v_jac": norme_v_jac,
        "norme_v_ref": norme_v_ref,
        "norme_w_jac": norme_w_jac,
        "err_pct": err_pct,
        "indices_actifs": indices_actifs,
        "mode_ref_reel": mode_ref_reel,
        "chemin_csv": chemin_csv,
    }


def tracer_resultats(
    profils,
    t_cmd,
    q_cmd,
    qd_cmd,
    t_mes=None,
    q_mes=None,
    qd_mes=None,
    v_niryo_mm_s=None,
    pos_niryo_0_mm=None,
    source_niryo="MGD numérique (simulation)",
    freq_mesure_hz=FREQUENCE_MESURE_HZ,
    chemin_csv=None,
):
    """
    Affiche le bilan numérique, génère le tableau CSV (t, q_Ji, qd_Ji, ||V||^J, ||V||^Niryo, % err)
    et trace 3 graphiques superposés :
      - Graphique 1 (axes[0]) : Position articulaire J(t) en degrés (Consigne vs Points bruts encodeurs)
      - Graphique 2 (axes[1]) : Vitesse articulaire J̇(t) en rad/s (Consigne vs Points dérivés par régression locale)
      - Graphique 3 (axes[2]) : Modules ||V||^J, ||V||^Niryo (mm/s) et ||⁰ω_E|| (rad/s) en courbes continues
    """
    print("\n==========================================================================")
    print(" RÉSUMÉ DU PROFIL DE VITESSE ARTICULAIRE")
    print("==========================================================================")
    for i, p in enumerate(profils):
        if not p["actif"]:
            continue
        note_tri = " [Profil triangulaire : angle trop court pour atteindre la consigne]" if p["triangulaire"] else ""
        print(
            f" • J{i+1} : {math.degrees(p['q0']):7.2f}° → {math.degrees(p['q_final']):7.2f}°  |  "
            f"Vitesse palier = {p['v_atteinte']:+8.4f} rad/s ({math.degrees(p['v_atteinte']):+6.2f}°/s)  |  "
            f"t_acc={p['t_acc']:.2f}s, t_const={p['t_const']:.2f}s, t_total={p['t_total']:.2f}s{note_tri}"
        )

        # Si l'essai a été réalisé sur le robot réel, affiche la vitesse moyenne mesurée sur le palier
        if t_mes is not None and p["t_const"] > 0.15:
            t1 = p["t_acc"] + 0.08 + 0.15 * p["t_const"]
            t2 = p["t_acc"] + 0.08 + 0.85 * p["t_const"]
            masque = (t_mes >= t1) & (t_mes <= t2)
            if np.any(masque):
                v_moy_mes = float(np.mean(qd_mes[masque, i]))
                ecart = abs(v_moy_mes - p["v_atteinte"])
                print(
                    f"        ↳ MESURE ENCODEUR ({freq_mesure_hz:g} Hz) sur le palier : {v_moy_mes:+8.4f} rad/s "
                    f"(écart = {ecart:.4f} rad/s)"
                )

    # En simulation hors-ligne, on applique la même fréquence FREQUENCE_MESURE_HZ pour visualiser le même nombre de points
    if t_mes is not None:
        t_ref, q_ref, qd_ref = t_mes, q_mes, qd_mes
    else:
        t_ref, q_ref, idx_sim = echantillonner_mesures_reelles(t_cmd, q_cmd, freq_hz=freq_mesure_hz)
        qd_ref = qd_cmd[idx_sim]

    bilan = construire_et_exporter_tableau_validation(
        t_ref=t_ref,
        q_ref=q_ref,
        qd_ref=qd_ref,
        profils=profils,
        v_niryo_mm_s=v_niryo_mm_s,
        pos_niryo_0_mm=pos_niryo_0_mm,
        source_niryo=source_niryo,
        freq_mesure_hz=freq_mesure_hz,
        chemin_csv=chemin_csv,
    )

    # Création de la figure Matplotlib comportant 3 sous-graphiques partageant le même axe temporel X
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.6), sharex=True)
    couleurs = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    taille_pt = 3.0 if len(t_ref) > 40 else 4.8

    for i in range(6):
        if not profils[i]["actif"]:
            continue
        c = couleurs[i]
        decal = 0.08 if t_mes is not None else 0.0
        # Courbes en pointillés ("--") = Consigne théorique envoyée au contrôleur
        axes[0].plot(t_cmd + decal, np.degrees(q_cmd[:, i]), "--", color=c, alpha=0.65, linewidth=1.2, label=f"J{i+1} consigne (°)")
        axes[1].plot(t_cmd + decal, qd_cmd[:, i], "--", color=c, alpha=0.65, linewidth=1.2, label=rf"$\dot{{J}}_{i+1}$ consigne (rad/s)")

        # Graphiques 1 et 2 : mesures articulaires tracées UNIQUEMENT par points (sans lignes de liaison)
        if t_mes is not None:
            axes[0].plot(
                t_mes,
                np.degrees(q_mes[:, i]),
                marker="o",
                linestyle="none",
                markersize=taille_pt,
                color=c,
                alpha=0.90,
                label=f"J{i+1} mesuré ({freq_mesure_hz:g} Hz)",
            )
            axes[1].plot(
                t_mes,
                qd_mes[:, i],
                marker="o",
                linestyle="none",
                markersize=taille_pt,
                color=c,
                alpha=0.90,
                label=rf"$\dot{{J}}_{i+1}$ mesuré ({freq_mesure_hz:g} Hz, LOESS)",
            )
        else:
            axes[0].plot(t_ref, np.degrees(q_ref[:, i]), marker="o", linestyle="none", markersize=taille_pt, color=c)
            axes[1].plot(t_ref, qd_ref[:, i], marker="o", linestyle="none", markersize=taille_pt, color=c)

    axes[0].set_ylabel("Angle J (°)")
    axes[0].set_title(
        f"Contrôle Articulaire et Validation de la Jacobienne — {len(t_ref)} pts à {freq_mesure_hz:g} Hz — Niryo Ned 2"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    axes[1].set_ylabel(r"Vitesse $\dot{J}$ (rad/s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)

    # 3ème graphique : modules des vitesses cartésiennes tracés en LIGNES propres (moins pollué)
    lbl_ref = (
        r"$\|V\|^{Niryo}$ /robot_state (mm/s)"
        if bilan["mode_ref_reel"]
        else r"$\|V\|^{MGD}$ dérivée MGD simu (mm/s)"
    )
    l_jac = axes[2].plot(
        t_ref,
        bilan["norme_v_jac"],
        linestyle="-",
        linewidth=2.0,
        color="#003366",
        label=r"$\|V\|^J$ Jacobienne (mm/s)",
    )
    l_ref = axes[2].plot(
        t_ref,
        bilan["norme_v_ref"],
        linestyle="--",
        linewidth=1.8,
        color="#059669",
        alpha=0.90,
        label=lbl_ref,
    )

    ax2_bis = axes[2].twinx()
    l_w = ax2_bis.plot(
        t_ref,
        bilan["norme_w_jac"],
        linestyle=":",
        linewidth=1.7,
        color="#cc3300",
        alpha=0.90,
        label=r"$\|{}^0\omega_E\|$ angulaire (rad/s)",
    )

    axes[2].set_xlabel("Temps (s)")
    axes[2].set_ylabel(r"$\|{}^0v_E\|$ (mm/s)", color="#003366")
    ax2_bis.set_ylabel(r"$\|{}^0\omega_E\|$ (rad/s)", color="#cc3300")
    axes[2].grid(True, alpha=0.3)

    # Légende unique regroupant les courbes des deux axes Y (gauche + droite)
    lignes_leg = l_jac + l_ref + l_w
    etiquettes_leg = [ln.get_label() for ln in lignes_leg]
    axes[2].legend(lignes_leg, etiquettes_leg, loc="upper right", fontsize=8)

    plt.tight_layout()
    if t_mes is not None:
        print("\n(Fermez la fenêtre du graphique pour lancer le retour automatique à l'origine J_i = 0°.)")
    plt.show()
    return bilan


# ==========================================================================================
# 5. MENU INTERACTIF DANS LE TERMINAL (SAISIE COMPLÉTÉE PAR 0, SORTIR & RETOUR ORIGINE)
# ==========================================================================================

def lire_6_valeurs(message, valeur_absolue=False):
    """
    Lit de 1 à 6 valeurs numériques saisies au clavier (séparées par des espaces)
    et complète automatiquement les articulations non saisies par 0.0.
    Exemple : '90 45' --> [90.0, 34.0, 0.0, 0.0, 0.0, 0.0]
    """
    while True:
        txt = input(message).strip()
        try:
            valeurs = [float(x) for x in txt.replace(",", ".").split()] if txt else []
        except ValueError:
            print("  [!] Entrée invalide : veuillez saisir uniquement des nombres séparés par des espaces.")
            continue

        if len(valeurs) > 6:
            print("  [!] Plus de 6 valeurs saisies : seules les 6 premières (J1..J6) sont conservées.")
            valeurs = valeurs[:6]
        if valeur_absolue:
            valeurs = [abs(v) for v in valeurs]
        while len(valeurs) < 6:
            valeurs.append(0.0)

        print(f"  ↳ Valeurs retenues [J1..J6] : {valeurs}")
        return valeurs


def main():
    ip_robot = "169.254.200.200"  # Adresse IP du Niryo Ned 2 connecté en Ethernet direct
    print("\n==========================================================================")
    print(" CONTRÔLE, MESURE & VALIDATION JACOBIENNE (J̇ en rad/s) — NIRYO NED 2")
    print("==========================================================================")
    print("Plafonds à Vitesse = 100 % : J1=0.785 | J2=0.5235 | J3=0.785 | J4=1.570 | J5=1.570 | J6=1.199 rad/s")
    print(f"Fréquence des mesures réelles configurée : {FREQUENCE_MESURE_HZ:g} Hz (dt = {1.0/FREQUENCE_MESURE_HZ:.3f} s)")

    while True:
        print("\n--------------------------------------------------------------------------")
        choix_exec = input(
            "Exécuter sur le robot réel (R), simulation hors-ligne (S), ou sortir (Q / Sortir) ? [R/S/Q, défaut=S] : "
        ).strip().upper()

        if choix_exec in ("Q", "SORTIR", "EXIT", "3"):
            print("Sortie du programme. Au revoir !")
            break

        mode_reel = (choix_exec == "R")

        # 1. Lecture de la posture initiale q0 (en radians) :
        #    - En mode Réel (R), interroge les 6 encodeurs du robot pour partir de sa posture actuelle.
        #    - En mode Simulation (S), part de la posture de référence Home [0, 0, 0, 0, 0, 0].
        if mode_reel:
            q0 = lire_posture_initiale(ip_robot)
            print("Position actuelle lue sur les encodeurs (°) :", [round(math.degrees(a), 2) for a in q0])
        else:
            q0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            print("Mode simulation hors-ligne : départ depuis Home [0°, 0°, 0°, 0°, 0°, 0°].")

        print("\nChoisissez comment définir votre mouvement :")
        print("  [1] MODE 1 : Je choisis l'ANGLE CIBLE (°) + la VITESSE (rad/s)  --> le code calcule le TEMPS")
        print("  [2] MODE 2 : Je choisis la VITESSE (rad/s) + le TEMPS (s)       --> le code calcule l'ANGLE FINAL")
        print("  [3] MODE 3 : Je choisis l'ANGLE CIBLE (°) + le TEMPS TOTAL (s)  --> le code calcule la VITESSE (rad/s)")
        print("  [Q] Revenir au menu principal / Sortir")
        mode = input("Votre choix [1, 2, 3 ou Q, défaut=1] : ").strip().upper()
        if mode in ("Q", "SORTIR", "EXIT"):
            continue
        if mode not in ("1", "2", "3"):
            mode = "1"

        # 2. Calcul des 6 profils trapézoïdaux (les articulations non saisies sont complétées par 0)
        profils = []
        try:
            if mode == "1":
                angles_cibles_deg = lire_6_valeurs(
                    "\nEntrez les ANGLES CIBLES J1..J6 en degrés (ex: '90 45' complète J3..J6 par 0) :\n> "
                )
                vitesses_rad_s = lire_6_valeurs(
                    "Entrez les VITESSES souhaitées J1..J6 en rad/s (ex: '0.4 0.4' complète par 0) :\n> ",
                    valeur_absolue=True,
                )
                for i in range(6):
                    q_cible_rad = math.radians(angles_cibles_deg[i])
                    profils.append(profil_1_axe_mode_angle_vitesse(q0[i], q_cible_rad, vitesses_rad_s[i], ACCEL_CONFORT_RAD_S2[i]))
            elif mode == "2":
                vitesses_rad_s = lire_6_valeurs(
                    "\nEntrez les VITESSES signées J1..J6 en rad/s (ex: '0.4' complète J2..J6 par 0) :\n> "
                )
                t_const = float(input("Pendant combien de secondes maintenir cette vitesse constante (ex: 1.5) ?\n> ").strip().replace(",", "."))
                for i in range(6):
                    profils.append(profil_1_axe_mode_vitesse_temps(q0[i], vitesses_rad_s[i], t_const, ACCEL_CONFORT_RAD_S2[i]))
            else:
                angles_cibles_deg = lire_6_valeurs(
                    "\nEntrez les ANGLES CIBLES J1..J6 en degrés (ex: '57.3' complète J2..J6 par 0) :\n> "
                )
                t_total = float(input("En combien de secondes au TOTAL effectuer le mouvement (ex: 3.0) ?\n> ").strip().replace(",", "."))
                for i in range(6):
                    q_cible_rad = math.radians(angles_cibles_deg[i])
                    profils.append(profil_1_axe_mode_angle_temps(i, q0[i], q_cible_rad, t_total, ACCEL_CONFORT_RAD_S2[i]))

            # 3. Discrétisation temporelle de la trajectoire des 6 axes au pas dt = 0.05 s (20 Hz)
            t_cmd, q_cmd, qd_cmd, points_ros, duree_max = construire_trajectoire_6_axes(profils)
        except ValueError as err:
            print(f"\n[!] Erreur de paramètre : {err}")
            continue

        # 4. Exécution sur le robot réel (ou simulation), affichage des 3 graphiques en points, puis retour à l'origine
        if mode_reel:
            t_mes, q_mes, qd_mes, v_niryo_mm_s, pos_niryo_0_mm, source_niryo = executer_et_mesurer_sur_robot(
                ip_robot, profils, points_ros, duree_max, freq_mesure_hz=FREQUENCE_MESURE_HZ
            )
            tracer_resultats(
                profils,
                t_cmd,
                q_cmd,
                qd_cmd,
                t_mes=t_mes,
                q_mes=q_mes,
                qd_mes=qd_mes,
                v_niryo_mm_s=v_niryo_mm_s,
                pos_niryo_0_mm=pos_niryo_0_mm,
                source_niryo=source_niryo,
                freq_mesure_hz=FREQUENCE_MESURE_HZ,
            )
            retourner_origine(ip_robot)
        else:
            tracer_resultats(profils, t_cmd, q_cmd, qd_cmd, freq_mesure_hz=FREQUENCE_MESURE_HZ)


if __name__ == "__main__":
    main()

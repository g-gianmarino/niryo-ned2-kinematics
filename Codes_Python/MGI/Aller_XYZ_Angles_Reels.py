# Envoie le Niryo Ned 2 vers des coordonnées X, Y, Z (en mm) en adaptant automatiquement
# l'orientation (roll, pitch, yaw) si nécessaire, puis lit les angles réels des encodeurs.
import math
import time
import numpy as np
from pyniryo2 import NiryoRobot

ip_robot = "169.254.200.200"


def pose_atteignable(robot, pose):
    """Vérifie via IK + FK du robot si la pose [x, y, z, roll, pitch, yaw] est atteignable."""
    try:
        joints = robot.arm.inverse_kinematics(pose)
        if not joints or len(joints) != 6:
            return False
        fk = robot.arm.forward_kinematics(joints)
        return math.dist([fk.x, fk.y, fk.z], pose[:3]) * 1000.0 < 10.0
    except Exception:
        return False


def trouver_pose_automatique(robot, x_m, y_m, z_m):
    """
    À partir uniquement de (x, y, z), trouve automatiquement une orientation (roll, pitch, yaw)
    atteignable par le robot :
      1. Garde l'orientation actuelle (comme Niryo Studio),
      2. Sinon teste pince horizontale (0°), vers le bas (90°), puis inclinée/vers le haut.
    """
    yaw_radial = math.atan2(y_m, x_m) if math.hypot(x_m, y_m) > 1e-4 else 0.0
    candidats = []

    try:
        p = robot.arm.get_pose()
        candidats.append((p.roll, p.pitch, p.yaw))
    except Exception:
        pass

    candidats.extend([
        (0.0, 0.0, 0.0),                        # pince horizontale vers l'avant (ex: position neutre)
        (0.0, 0.0, yaw_radial),                 # pince horizontale radiale (points sur les côtés)
        (0.0, math.pi / 2.0, 0.0),              # pince vers le bas
        (0.0, math.pi / 2.0, yaw_radial),       # pince vers le bas (radiale)
    ])
    for pitch_deg in (45, 30, 60, -30, -45, -60, -90):
        pitch_rad = math.radians(pitch_deg)
        candidats.append((0.0, pitch_rad, yaw_radial))
        if abs(yaw_radial) > 1e-3:
            candidats.append((0.0, pitch_rad, 0.0))

    for roll, pitch, yaw in candidats:
        pose = [x_m, y_m, z_m, roll, pitch, yaw]
        if pose_atteignable(robot, pose):
            return pose
    return None


def main():
    robot = NiryoRobot(ip_robot)
    client = robot.arm.client
    try:
        print(f"Connecté au robot sur l'IP {ip_robot}")
        print("Donnez les coordonnées en mm comme cela: 250 0 150")

        while True:
            entree = input("\nX Y Z ou 'q' pour quitter : ").strip()
            if entree.lower() == "q":
                break

            try:
                valeurs = [float(v) for v in entree.split()]
                if len(valeurs) != 3:
                    raise ValueError
            except ValueError:
                print("Entrée invalide. Saisissez 3 nombres : X Y Z (en mm), ex: 250 0 150")
                continue

            x_m, y_m, z_m = [v / 1000.0 for v in valeurs]
            pose_cible = trouver_pose_automatique(robot, x_m, y_m, z_m)

            if pose_cible is None:
                print(f"Position ({valeurs[0]:g}, {valeurs[1]:g}, {valeurs[2]:g}) mm hors de l'espace de travail.")
                continue

            robot.arm.move_pose(pose_cible)
            time.sleep(1.0)

            juntas = robot.arm.get_joints()
            print("Angles réels (deg) :", [round(float(np.degrees(a)), 3) for a in juntas])
            print("Angles réels (rad) :", [round(float(a), 4) for a in juntas])

        robot.arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    finally:
        client.should_run = False
        time.sleep(0.15)
        if client.is_connected:
            del robot
        else:
            robot.end()


if __name__ == "__main__":
    main()

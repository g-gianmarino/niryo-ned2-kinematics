# %% [1] MATRICES DU MGD (Exécuter une seule fois "Run Below")
import sympy as sp
import math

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
print("Multiplication des matrices T0_E = T0_1 * T1_2 * T2_3 * T3_4 * T4_5 * T5_6 * T6_E")
T0_E = T0_1 * T1_2 * T2_3 * T3_4 * T4_5 * T5_6 * T6_E

print("Modèle prêt en mémoire : appuyez sur 'Run Cell' en bas pour ouvrir l'interface IHM.")


# %% [2] INTERFACE IHM (Fenêtre graphique simple pour saisir J1..J6 avec "Entrée")
import tkinter as tk
from tkinter import ttk, messagebox

def ouvrir_ihm():
    fenetre = tk.Tk()
    fenetre.title("IHM - MGD Niryo Ned2 (Solide Articulé)")
    fenetre.resizable(True, True)

    # Met la fenêtre au premier plan à l'ouverture
    fenetre.lift()
    fenetre.attributes("-topmost", True)
    fenetre.after(200, lambda: fenetre.attributes("-topmost", False))

    cadre_principal = ttk.Frame(fenetre, padding=15)
    cadre_principal.pack(fill="both", expand=True)

    # Titre et instructions
    lbl_titre = ttk.Label(
        cadre_principal,
        text="Calcul du MGD - Niryo Ned2",
        font=("Segoe UI", 12, "bold")
    )
    lbl_titre.pack(anchor="w", pady=(0, 4))

    lbl_instr = ttk.Label(
        cadre_principal,
        text="Tapez l'angle (en °) puis appuyez sur [Entrée] pour passer au suivant :",
        font=("Segoe UI", 9)
    )
    lbl_instr.pack(anchor="w", pady=(0, 10))

    # Cadre des 6 entrées J1..J6
    cadre_saisie = ttk.LabelFrame(cadre_principal, text=" Angles Articulaires (degrés) ", padding=10)
    cadre_saisie.pack(fill="x", pady=(0, 10))

    noms_joints = ["J1", "J2", "J3", "J4", "J5", "J6"]
    entrees = []
    labels_etat = []

    for i, nom in enumerate(noms_joints):
        lbl = ttk.Label(cadre_saisie, text=f"Angle {nom} (°) :", font=("Segoe UI", 10, "bold"), width=14)
        lbl.grid(row=i, column=0, padx=(5, 5), pady=4, sticky="w")

        entree = ttk.Entry(cadre_saisie, font=("Consolas", 11), width=16, justify="right")
        entree.grid(row=i, column=1, padx=5, pady=4)
        if i > 0:
            entree.configure(state="disabled")
        entrees.append(entree)

        lbl_ok = ttk.Label(cadre_saisie, text="← appuyez sur Entrée" if i == 0 else "", font=("Segoe UI", 8), foreground="gray")
        lbl_ok.grid(row=i, column=2, padx=8, pady=4, sticky="w")
        labels_etat.append(lbl_ok)

    # Zone d'affichage des résultats (style Bloc-notes)
    cadre_resultats = ttk.LabelFrame(cadre_principal, text=" Résultats du Calcul (Position & Orientation) ", padding=8)
    cadre_resultats.pack(fill="both", expand=True, pady=(0, 12))

    zone_texte = tk.Text(
        cadre_resultats,
        height=11,
        width=52,
        font=("Consolas", 10),
        state="disabled",
        bg="#ffffff",
        relief="solid",
        borderwidth=1
    )
    zone_texte.pack(fill="both", expand=True)

    def afficher_texte( contenu):
        zone_texte.configure(state="normal")
        zone_texte.delete("1.0", tk.END)
        zone_texte.insert(tk.END, contenu)
        zone_texte.configure(state="disabled")

    def calculer_mgd():
        valeurs_deg = []
        for i, entree in enumerate(entrees):
            texte = entree.get().strip().replace(',', '.')
            if texte == "":
                texte = "0.0"
                entree.configure(state="normal")
                entree.delete(0, tk.END)
                entree.insert(0, "0.0")
            try:
                valeurs_deg.append(float(texte))
            except ValueError:
                messagebox.showerror("Erreur de saisie", f"Valeur invalide pour J{i+1} : '{entree.get()}'\nVeuillez entrer un nombre (ex: -76.847).")
                entree.focus_set()
                entree.selection_range(0, tk.END)
                return

        J1_deg, J2_deg, J3_deg, J4_deg, J5_deg, J6_deg = valeurs_deg

        # Conversion exacte en radians pour substitution dans T0_E
        valeurs_angles = {
            J1: sp.Rational(str(J1_deg)) * sp.pi / 180,
            J2: sp.Rational(str(J2_deg)) * sp.pi / 180,
            J3: sp.Rational(str(J3_deg)) * sp.pi / 180,
            J4: sp.Rational(str(J4_deg)) * sp.pi / 180,
            J5: sp.Rational(str(J5_deg)) * sp.pi / 180,
            J6: sp.Rational(str(J6_deg)) * sp.pi / 180,
        }

        T_num = T0_E.subs(valeurs_angles).evalf()

        # Extraction de la position (Px, Py, Pz) dans la 4ème colonne
        Px = float(T_num[0, 3])
        Py = float(T_num[1, 3])
        Pz = float(T_num[2, 3])

        # Extraction des 9 composantes de la sous-matrice de rotation 3x3 (R0_E)
        r11, r12, r13 = float(T_num[0, 0]), float(T_num[0, 1]), float(T_num[0, 2])
        r21, r22, r23 = float(T_num[1, 0]), float(T_num[1, 1]), float(T_num[1, 2])
        r31, r32, r33 = float(T_num[2, 0]), float(T_num[2, 1]), float(T_num[2, 2])

        # Calcul des angles Roll-Pitch-Yaw en radians
        if r11 == 0 and r21 == 0:
            beta_rad  = math.pi / 2
            alpha_rad = 0.0
            gamma_rad = math.atan2(r12, r22)
        else:
            beta_rad  = math.atan2(-r31, math.sqrt(r11**2 + r21**2))
            alpha_rad = math.atan2(r21, r11)
            gamma_rad = math.atan2(r32, r33)

        gamma_deg = math.degrees(gamma_rad)  # Roll en degrés (rotation autour de x0)
        beta_deg  = math.degrees(beta_rad)   # Pitch en degrés (rotation autour de y0)
        alpha_deg = math.degrees(alpha_rad)  # Yaw en degrés (rotation autour de z0)

        resultat_str = (
            f"Angles : [{J1_deg}°, {J2_deg}°, {J3_deg}°, {J4_deg}°, {J5_deg}°, {J6_deg}°]\n"
            f"--------------------------------------------------\n"
            f"--- POSITION (mm) ---\n"
            f"X = {Px:9.3f} mm\n"
            f"Y = {Py:9.3f} mm\n"
            f"Z = {Pz:9.3f} mm\n\n"
            f"--- ORIENTATION RPY ---\n"
            f"Roll  (gamma / X0) = {gamma_deg:8.3f}°  ({gamma_rad:7.4f} rad)\n"
            f"Pitch (beta  / Y0) = {beta_deg:8.3f}°  ({beta_rad:7.4f} rad)\n"
            f"Yaw   (alpha / Z0) = {alpha_deg:8.3f}°  ({alpha_rad:7.4f} rad)"
        )

        afficher_texte(resultat_str)
        print("\n" + resultat_str)

    def valider_et_suivant(index):
        entree_actuelle = entrees[index]
        texte = entree_actuelle.get().strip().replace(',', '.')
        if texte == "":
            texte = "0.0"
            entree_actuelle.delete(0, tk.END)
            entree_actuelle.insert(0, "0.0")
        try:
            float(texte)
        except ValueError:
            messagebox.showerror("Erreur de saisie", f"Valeur invalide pour J{index+1} : '{entree_actuelle.get()}'\nVeuillez entrer un nombre.")
            entree_actuelle.selection_range(0, tk.END)
            return

        labels_etat[index].configure(text="✓ OK", foreground="green")

        if index < 5:
            # Débloque et passe au Joint suivant
            entrees[index + 1].configure(state="normal")
            labels_etat[index + 1].configure(text="← appuyez sur Entrée", foreground="gray")
            entrees[index + 1].focus_set()
            entrees[index + 1].selection_range(0, tk.END)
        else:
            # Après le 6ème angle (J6), lance automatiquement le calcul
            calculer_mgd()

    for idx, entree in enumerate(entrees):
        entree.bind("<Return>", lambda event, i=idx: valider_et_suivant(i))
        entree.bind("<KP_Enter>", lambda event, i=idx: valider_et_suivant(i))

    def reinitialiser():
        for i, entree in enumerate(entrees):
            entree.configure(state="normal")
            entree.delete(0, tk.END)
            if i > 0:
                entree.configure(state="disabled")
                labels_etat[i].configure(text="", foreground="gray")
            else:
                labels_etat[i].configure(text="← appuyez sur Entrée", foreground="gray")
        afficher_texte("En attente de la saisie des 6 angles (J1 à J6)...")
        entrees[0].focus_set()

    # Boutons d'action en bas
    cadre_boutons = ttk.Frame(cadre_principal)
    cadre_boutons.pack(fill="x", pady=(4, 4))

    btn_calc = ttk.Button(cadre_boutons, text="Calculer", command=calculer_mgd)
    btn_calc.pack(side="left", expand=True, fill="x", padx=(0, 6), ipady=6)

    btn_reset = ttk.Button(cadre_boutons, text="Nouveau / Effacer", command=reinitialiser)
    btn_reset.pack(side="left", expand=True, fill="x", padx=(6, 0), ipady=6)

    afficher_texte("En attente de la saisie des 6 angles (J1 à J6)...")

    # Ajuste automatiquement la taille de la fenêtre au contenu
    fenetre.update_idletasks()
    fenetre_largeur = max(480, fenetre.winfo_reqwidth())
    fenetre_hauteur = fenetre.winfo_reqheight() + 10
    fenetre.geometry(f"{fenetre_largeur}x{fenetre_hauteur}")
    fenetre.minsize(fenetre_largeur, fenetre_hauteur)

    entrees[0].focus_set()
    fenetre.mainloop()

ouvrir_ihm()
# %%

# %% [1] DÉRIVÉES PARTIELLES PUREMENT SYMBOLIQUES DE Px, Py, Pz (SANS SUBSTITUTION NUMÉRIQUE)
import sympy as sp

print("\n--- 1. MATRICES DU MGD ET DÉRIVÉES SYMBOLIQUES (SOLIDE x ARTICULAIRE) ---")

# Variables articulaires symboliques
J1, J2, J3, J4, J5, J6 = sp.symbols('J1 J2 J3 J4 J5 J6')
articulations = [J1, J2, J3, J4, J5, J6]

# Longueurs géométriques symboliques du Niryo Ned2 (sans valeurs numériques)
L0, L1, L2x, L2, L3x, L3, L4, L5x, L5, L6 = sp.symbols(
    'L0 L1 L2x L2 L3x L3 L4 L5x L5 L6'
)

# Définition directe des matrices homogènes simplifiées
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

# Extraction et regroupement trigonométrique de Px, Py, Pz (avec J2 + J3)
Px = sp.trigsimp(T0_E[0, 3])
Py = sp.trigsimp(T0_E[1, 3])
Pz = sp.trigsimp(T0_E[2, 3])

# Symboles compacts pour l'affichage (Ci = cos(Ji), Si = sin(Ji), C23 = cos(J2+J3), ...)
C1, S1, C2, S2, C3, S3, C4, S4, C5, S5, C6, S6, C23, S23 = sp.symbols(
    'C1 S1 C2 S2 C3 S3 C4 S4 C5 S5 C6 S6 C23 S23'
)
L01, L34, L56 = sp.symbols('(L0+L1) (L3+L4) (L5+L6)')

subs_compact = {
    sp.cos(J2 + J3): C23, sp.sin(J2 + J3): S23,
    sp.cos(J1): C1, sp.sin(J1): S1,
    sp.cos(J2): C2, sp.sin(J2): S2,
    sp.cos(J3): C3, sp.sin(J3): S3,
    sp.cos(J4): C4, sp.sin(J4): S4,
    sp.cos(J5): C5, sp.sin(J5): S5,
    sp.cos(J6): C6, sp.sin(J6): S6,
}

def formatar_compacto(expr):
    """Remplace cos/sin par Ci/Si/C23/S23 et regroupe (L0+L1), (L3+L4), (L5+L6)."""
    e = expr.subs(subs_compact)
    e = sp.expand(sp.expand(e).subs({L1: L01 - L0, L4: L34 - L3, L6: L56 - L5}))
    return sp.collect(e, [C1, S1, C23, S23, C4, S4, C5, S5])

print("\n--- ÉQUATIONS DE POSITION (MGD) ---")
print(f"Px = {formatar_compacto(Px)}")
print(f"Py = {formatar_compacto(Py)}")
print(f"Pz = {formatar_compacto(Pz)}")

# Calcul des dérivées partielles par rapport à J1, J2, ..., J6
print("\n--- DÉRIVÉES PARTIELLES DE Px, Py, Pz PAR RAPPORT À CHAQUE Ji ---")
for i, j in enumerate(articulations, start=1):
    dPx_dJi = formatar_compacto(sp.diff(Px, j))
    dPy_dJi = formatar_compacto(sp.diff(Py, j))
    dPz_dJi = formatar_compacto(sp.diff(Pz, j))
    print(f"\n[Dérivées par rapport à J{i}]")
    print(f"  dPx / dJ{i} = {dPx_dJi}")
    print(f"  dPy / dJ{i} = {dPy_dJi}")
    print(f"  dPz / dJ{i} = {dPz_dJi}")
# %%

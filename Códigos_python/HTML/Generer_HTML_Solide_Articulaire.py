"""
Script de génération formelle (Calcul Symbolique CAS) des matrices du MGD Niryo Ned2
selon la méthode : Transformation Solide × Transformation Articulaire (repères URDF Niryo).
Génère 4 fichiers HTML dans D:\\NIRYO\\Documentation\\Visualização calculos\\Solide_Articulaire :
  1) matrices_elementaires_solide_articulaire.html (Toutes les matrices élémentaires Solide × Articulaire)
  2) multiplication_etape_par_etape_solide_articulaire.html (Multiplication étape par étape 2 à 2)
  3) equations_mgd_solide_articulaire.html (Décomposition vectorielle, R0_6, R0_E, r_ij et Px, Py, Pz)
  4) matrice_0R6_solide_articulaire.html (Vue dédiée et prête pour le rapport de la matrice de rotation 0R6)
"""

import glob
import os
import shutil
import sympy as sp

# 1. Déclaration des variables symboliques
J1, J2, J3, J4, J5, J6 = sp.symbols('J1 J2 J3 J4 J5 J6')
L0, L1, L2, L2x, L3x, L3, L4, L5, L5x, L6 = sp.symbols(
    'L_0 L_1 L_2 L_{2x} L_{3x} L_3 L_4 L_5 L_{5x} L_6'
)

# Symboles abrégés pour l'affichage compact
C1, S1 = sp.symbols('C_1 S_1')
C2, S2 = sp.symbols('C_2 S_2')
C3, S3 = sp.symbols('C_3 S_3')
C4, S4 = sp.symbols('C_4 S_4')
C5, S5 = sp.symbols('C_5 S_5')
C6, S6 = sp.symbols('C_6 S_6')
C23, S23 = sp.symbols('C_{23} S_{23}')


# 2. Fonctions de construction : Transformation Solide et Transformation Articulaire
def transformation_solide(axe, alpha, tx, ty, tz):
    if axe == 'X':
        R = sp.Matrix([
            [1, 0, 0],
            [0, sp.cos(alpha), -sp.sin(alpha)],
            [0, sp.sin(alpha),  sp.cos(alpha)]
        ])
    elif axe == 'Y':
        R = sp.Matrix([
            [ sp.cos(alpha), 0, sp.sin(alpha)],
            [0, 1, 0],
            [-sp.sin(alpha), 0, sp.cos(alpha)]
        ])
    elif axe == 'Z':
        R = sp.Matrix([
            [sp.cos(alpha), -sp.sin(alpha), 0],
            [sp.sin(alpha),  sp.cos(alpha), 0],
            [0, 0, 1]
        ])
    else:
        R = sp.eye(3)

    return sp.Matrix([
        [R[0, 0], R[0, 1], R[0, 2], tx],
        [R[1, 0], R[1, 1], R[1, 2], ty],
        [R[2, 0], R[2, 1], R[2, 2], tz],
        [0,       0,       0,       1]
    ])


def transformation_articulaire(theta):
    return sp.Matrix([
        [sp.cos(theta), -sp.sin(theta), 0, 0],
        [sp.sin(theta),  sp.cos(theta), 0, 0],
        [0,              0,             1, 0],
        [0,              0,             0, 1]
    ])


def formatar_notacao_compacta(matriz):
    m_simp = sp.trigsimp(matriz)
    substituicoes = {
        sp.cos(J2 + J3): C23, sp.sin(J2 + J3): S23,
        sp.cos(J1): C1, sp.sin(J1): S1,
        sp.cos(J2): C2, sp.sin(J2): S2,
        sp.cos(J3): C3, sp.sin(J3): S3,
        sp.cos(J4): C4, sp.sin(J4): S4,
        sp.cos(J5): C5, sp.sin(J5): S5,
        sp.cos(J6): C6, sp.sin(J6): S6,
    }
    return sp.Matrix(m_simp.subs(substituicoes))


def calculer_modele():
    # Matrices élémentaires : Solide * Articulaire
    TS_01 = transformation_solide(None, 0,        0,   0,   L0)
    TA_01 = transformation_articulaire(J1)
    T0_1  = TS_01 * TA_01

    TS_12 = transformation_solide('X',  sp.pi/2,  0,   0,   L1)
    TA_12 = transformation_articulaire(J2)
    T1_2  = TS_12 * TA_12

    TS_23 = transformation_solide('Z',  sp.pi/2,  L2x, L2,  0)
    TA_23 = transformation_articulaire(J3)
    T2_3  = TS_23 * TA_23

    TS_34 = transformation_solide('X',  sp.pi/2,  L3x, -L3, 0)
    TA_34 = transformation_articulaire(J4)
    T3_4  = TS_34 * TA_34

    TS_45 = transformation_solide('X', -sp.pi/2,  0,   0,   L4)
    TA_45 = transformation_articulaire(J5)
    T4_5  = TS_45 * TA_45

    TS_56 = transformation_solide('X',  sp.pi/2,  L5x, -L5, 0)
    TA_56 = transformation_articulaire(J6)
    T5_6  = TS_56 * TA_56

    T6_Ep = transformation_solide('X', 0, 0, 0, L6)
    TEp_E = transformation_solide('Y', -sp.pi/2, 0, 0, 0) * transformation_solide('X', sp.pi, 0, 0, 0)
    T6_E  = T6_Ep * TEp_E

    # Produits intermédiaires
    T0_2_raw = sp.trigsimp(T0_1 * T1_2)
    T2_4_raw = sp.trigsimp(T2_3 * T3_4)
    T4_6_raw = sp.trigsimp(T4_5 * T5_6)
    T0_4_raw = sp.trigsimp(T0_2_raw * T2_4_raw)

    T0_2 = formatar_notacao_compacta(T0_2_raw)
    T2_4 = formatar_notacao_compacta(T2_4_raw)
    T4_6 = formatar_notacao_compacta(T4_6_raw)
    T0_4 = formatar_notacao_compacta(T0_4_raw)
    T0_4[1, 0] = -C1*S4 - C4*S1*S23

    # Harmonisation de la 4ème colonne de T0_4
    T0_4[0, 3] = C1*(L3*C23 - L2*S2 + L2x*C2 - L3x*S23)
    T0_4[1, 3] = S1*(L3*C23 - L2*S2 + L2x*C2 - L3x*S23)
    T0_4[2, 3] = (L0 + L1) + L2*C2 + L2x*S2 + L3*S23 + L3x*C23

    T0_6 = T0_4 * T4_6
    # Harmonisation factorisée de la 4ème colonne de T0_6
    T0_6[0, 3] = (
        C1*((L3 + L4)*C23 - L2*S2 + L2x*C2 - L3x*S23)
        + L5*(C1*C5*C23 + S5*(-C1*C4*S23 + S1*S4))
        - L5x*(C1*S5*C23 - C5*(-C1*C4*S23 + S1*S4))
    )
    T0_6[1, 3] = (
        S1*((L3 + L4)*C23 - L2*S2 + L2x*C2 - L3x*S23)
        + L5*(S1*C5*C23 - S5*(S1*C4*S23 + C1*S4))
        - L5x*(S1*S5*C23 + C5*(S1*C4*S23 + C1*S4))
    )
    T0_6[2, 3] = (
        (L0 + L1) + L2*C2 + L2x*S2 + (L3 + L4)*S23 + L3x*C23
        + L5*(C4*S5*C23 + C5*S23)
        - L5x*(S5*S23 - C4*C5*C23)
    )

    T0_E = T0_6 * T6_E
    # Harmonisation factorisée de la 4ème colonne de T0_E
    T0_E[0, 3] = (
        C1*((L3 + L4)*C23 - L2*S2 + L2x*C2 - L3x*S23)
        + (L5 + L6)*(C1*C5*C23 + S5*(-C1*C4*S23 + S1*S4))
        - L5x*(C1*S5*C23 - C5*(-C1*C4*S23 + S1*S4))
    )
    T0_E[1, 3] = (
        S1*((L3 + L4)*C23 - L2*S2 + L2x*C2 - L3x*S23)
        + (L5 + L6)*(S1*C5*C23 - S5*(S1*C4*S23 + C1*S4))
        - L5x*(S1*S5*C23 + C5*(S1*C4*S23 + C1*S4))
    )
    T0_E[2, 3] = (
        (L0 + L1) + L2*C2 + L2x*S2 + (L3 + L4)*S23 + L3x*C23
        + (L5 + L6)*(C4*S5*C23 + C5*S23)
        - L5x*(S5*S23 - C4*C5*C23)
    )

    R0_6_raw = T0_6[:3, :3]
    # Harmonisation factorisée (par C_6 et S_6) de la matrice de rotation 3x3 R0_6
    R0_6 = sp.Matrix([
        [
            -C6*(C1*C23*S5 + C5*(C1*C4*S23 - S1*S4)) + S6*(C1*S4*S23 + C4*S1),
             S6*(C1*C23*S5 + C5*(C1*C4*S23 - S1*S4)) + C6*(C1*S4*S23 + C4*S1),
             C1*C5*C23 - S5*(C1*C4*S23 - S1*S4),
        ],
        [
            -C6*(S1*C23*S5 + C5*(S1*C4*S23 + C1*S4)) + S6*(S1*S4*S23 - C1*C4),
             S6*(S1*C23*S5 + C5*(S1*C4*S23 + C1*S4)) + C6*(S1*S4*S23 - C1*C4),
             S1*C5*C23 - S5*(S1*C4*S23 + C1*S4),
        ],
        [
             C6*(C4*C5*C23 - S5*S23) - S6*C23*S4,
            -S6*(C4*C5*C23 - S5*S23) - C6*C23*S4,
             C4*S5*C23 + C5*S23,
        ],
    ])
    assert sp.simplify(sp.expand(R0_6_raw - R0_6)) == sp.zeros(3, 3), "Erreur de factorisation sur R0_6"

    R0_E = T0_E[:3, :3]

    elem = {
        'TS_01': TS_01, 'TA_01': formatar_notacao_compacta(TA_01), 'T0_1': formatar_notacao_compacta(T0_1),
        'TS_12': TS_12, 'TA_12': formatar_notacao_compacta(TA_12), 'T1_2': formatar_notacao_compacta(T1_2),
        'TS_23': TS_23, 'TA_23': formatar_notacao_compacta(TA_23), 'T2_3': formatar_notacao_compacta(T2_3),
        'TS_34': TS_34, 'TA_34': formatar_notacao_compacta(TA_34), 'T3_4': formatar_notacao_compacta(T3_4),
        'TS_45': TS_45, 'TA_45': formatar_notacao_compacta(TA_45), 'T4_5': formatar_notacao_compacta(T4_5),
        'TS_56': TS_56, 'TA_56': formatar_notacao_compacta(TA_56), 'T5_6': formatar_notacao_compacta(T5_6),
        'T6_Ep': T6_Ep, 'TEp_E': TEp_E, 'T6_E': T6_E,
    }
    return elem, T0_2, T2_4, T4_6, T0_4, T0_6, T0_E, R0_6, R0_E


def generer_html_matrices_elementaires():
    elem, _, _, _, _, _, _, _, _ = calculer_modele()
    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Matrices Élémentaires MGD - Transformation Solide × Articulaire</title>
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 25px; font-size: 15px; background-color: white; color: #222; }}
        h2 {{ color: #003366; }}
        h3 {{ color: #0056b3; border-bottom: 1px solid #ccc; padding-bottom: 5px; margin-top: 25px; }}
        .math-container {{ background-color: #f8f9fa; padding: 15px 20px; border: 1px solid #dee2e6; border-radius: 6px; margin-bottom: 22px; overflow-x: auto; box-shadow: 2px 2px 5px rgba(0,0,0,0.04); }}
        table {{ border-collapse: collapse; margin: 15px 0 25px 0; width: 100%; max-width: 950px; }}
        th, td {{ border: 1px solid #bbb; padding: 8px 12px; text-align: center; }}
        th {{ background-color: #e9ecef; color: #003366; }}
    </style>
</head>
<body>
    <h2>Matrices Élémentaires du MGD — Méthode Transformation Solide × Transformation Articulaire</h2>
    <p>Formulation canonique (<i>"Tout Roule"</i>) basée sur les repères natifs du Niryo Ned2 (URDF) permettant de prendre en compte directement les doubles décalages \\((x, y)\\) sans repère intermédiaire artificiel :</p>
    <div class="math-container">
        $$ ^iT_{{i+1}} = \\underbrace{{^iT_{{solide}}}}_{{\\text{{Translation + Rotation fixe dans }} R_i}} \\times \\underbrace{{T_{{articulaire}}(J_{{i+1}})}}_{{\\text{{Rotation }} \\text{{Rot}}(Z, J_{{i+1}})}} \\quad \\text{{avec}} \\quad C_i = \\cos(J_i),\\; S_i = \\sin(J_i) $$
    </div>

    <h3>Tableau des paramètres géométriques et transformations (URDF Niryo Ned2)</h3>
    <table>
        <tr>
            <th>Transition</th>
            <th>\\(R_0 \\to R_1\\)</th>
            <th>\\(R_1 \\to R_2\\)</th>
            <th>\\(R_2 \\to R_3\\)</th>
            <th>\\(R_3 \\to R_4\\)</th>
            <th>\\(R_4 \\to R_5\\)</th>
            <th>\\(R_5 \\to R_6\\)</th>
            <th>\\(R_6 \\to R_{{E'}}\\)</th>
            <th>\\(R_{{E'}} \\to R_E\\)</th>
        </tr>
        <tr>
            <td><b>Paramètres</b></td>
            <td>\\(L_0 = 101,30\\text{{ mm}}\\)</td>
            <td>\\(L_1 = 65,00\\text{{ mm}}\\)</td>
            <td>\\(L_{{2x}} = 12,00\\text{{ mm}}\\)<br>\\(L_2 = 221,00\\text{{ mm}}\\)</td>
            <td>\\(L_{{3x}} = 32,50\\text{{ mm}}\\)<br>\\(L_3 = 65,00\\text{{ mm}}\\)</td>
            <td>\\(L_4 = 170,00\\text{{ mm}}\\)</td>
            <td>\\(L_{{5x}} = 9,25\\text{{ mm}}\\)<br>\\(L_5 = 19,70\\text{{ mm}}\\)</td>
            <td>\\(L_6 = 113,50\\text{{ mm}}\\)</td>
            <td>\\(L_E = 0\\text{{ mm}}\\)<br>\\((O_{{E'}} = O_E)\\)</td>
        </tr>
        <tr>
            <td><b>Translation Solide</b></td>
            <td>\\((0,\\; 0,\\; L_0)^T\\)</td>
            <td>\\((0,\\; 0,\\; L_1)^T\\)</td>
            <td>\\((L_{{2x}},\\; L_2,\\; 0)^T\\)</td>
            <td>\\((L_{{3x}},\\; -L_3,\\; 0)^T\\)</td>
            <td>\\((0,\\; 0,\\; L_4)^T\\)</td>
            <td>\\((L_{{5x}},\\; -L_5,\\; 0)^T\\)</td>
            <td>\\((0,\\; 0,\\; L_6)^T\\)</td>
            <td>\\((0,\\; 0,\\; 0)^T\\)</td>
        </tr>
        <tr>
            <td><b>Rotation Solide</b></td>
            <td>\\(I_{{3\\times 3}}\\)</td>
            <td>\\(\\text{{Rot}}(X_1, +\\frac{{\\pi}}{{2}})\\)</td>
            <td>\\(\\text{{Rot}}(Z_2, +\\frac{{\\pi}}{{2}})\\)</td>
            <td>\\(\\text{{Rot}}(X_3, +\\frac{{\\pi}}{{2}})\\)</td>
            <td>\\(\\text{{Rot}}(X_4, -\\frac{{\\pi}}{{2}})\\)</td>
            <td>\\(\\text{{Rot}}(X_5, +\\frac{{\\pi}}{{2}})\\)</td>
            <td>\\(I_{{3\\times 3}}\\)</td>
            <td>\\(\\text{{Rot}}(Y_{{E'}}, -\\frac{{\\pi}}{{2}}) \\cdot \\text{{Rot}}(X_{{E'}}, \\pi)\\)</td>
        </tr>
        <tr>
            <td><b>Rotation Articulaire</b></td>
            <td>\\(\\text{{Rot}}(Z_1, J_1)\\)</td>
            <td>\\(\\text{{Rot}}(Z_2, J_2)\\)</td>
            <td>\\(\\text{{Rot}}(Z_3, J_3)\\)</td>
            <td>\\(\\text{{Rot}}(Z_4, J_4)\\)</td>
            <td>\\(\\text{{Rot}}(Z_5, J_5)\\)</td>
            <td>\\(\\text{{Rot}}(Z_6, J_6)\\)</td>
            <td>\\(I_{{3\\times 3}}\\) (Fixe)</td>
            <td>\\(I_{{3\\times 3}}\\) (Fixe)</td>
        </tr>
    </table>

    <div class="math-container">
        <h3>1. Passage \\(R_0 \\to R_1\\) : Matrice \\(^0T_1\\)</h3>
        $$ ^0T_1 = {sp.latex(elem['TS_01'])} {sp.latex(elem['TA_01'])} = {sp.latex(elem['T0_1'])} $$
    </div>

    <div class="math-container">
        <h3>2. Passage \\(R_1 \\to R_2\\) : Matrice \\(^1T_2\\)</h3>
        $$ ^1T_2 = \\left[\\begin{{matrix}}1 & 0 & 0 & 0\\\\0 & C_{{\\pi/2}} & -S_{{\\pi/2}} & 0\\\\0 & S_{{\\pi/2}} & C_{{\\pi/2}} & L_1\\\\0 & 0 & 0 & 1\\end{{matrix}}\\right] {sp.latex(elem['TA_12'])} = {sp.latex(elem['TS_12'])} {sp.latex(elem['TA_12'])} = {sp.latex(elem['T1_2'])} $$
    </div>

    <div class="math-container">
        <h3>3. Passage \\(R_2 \\to R_3\\) : Matrice \\(^2T_3\\) (Double décalage \\(L_{{2x}}, L_2\\))</h3>
        $$ ^2T_3 = \\left[\\begin{{matrix}}C_{{\\pi/2}} & -S_{{\\pi/2}} & 0 & L_{{2x}}\\\\S_{{\\pi/2}} & C_{{\\pi/2}} & 0 & L_2\\\\0 & 0 & 1 & 0\\\\0 & 0 & 0 & 1\\end{{matrix}}\\right] {sp.latex(elem['TA_23'])} = {sp.latex(elem['TS_23'])} {sp.latex(elem['TA_23'])} = {sp.latex(elem['T2_3'])} $$
    </div>

    <div class="math-container">
        <h3>4. Passage \\(R_3 \\to R_4\\) : Matrice \\(^3T_4\\) (Double décalage \\(L_{{3x}}, -L_3\\))</h3>
        $$ ^3T_4 = \\left[\\begin{{matrix}}1 & 0 & 0 & L_{{3x}}\\\\0 & C_{{\\pi/2}} & -S_{{\\pi/2}} & -L_3\\\\0 & S_{{\\pi/2}} & C_{{\\pi/2}} & 0\\\\0 & 0 & 0 & 1\\end{{matrix}}\\right] {sp.latex(elem['TA_34'])} = {sp.latex(elem['TS_34'])} {sp.latex(elem['TA_34'])} = {sp.latex(elem['T3_4'])} $$
    </div>

    <div class="math-container">
        <h3>5. Passage \\(R_4 \\to R_5\\) : Matrice \\(^4T_5\\)</h3>
        $$ ^4T_5 = \\left[\\begin{{matrix}}1 & 0 & 0 & 0\\\\0 & C_{{-\\pi/2}} & -S_{{-\\pi/2}} & 0\\\\0 & S_{{-\\pi/2}} & C_{{-\\pi/2}} & L_4\\\\0 & 0 & 0 & 1\\end{{matrix}}\\right] {sp.latex(elem['TA_45'])} = {sp.latex(elem['TS_45'])} {sp.latex(elem['TA_45'])} = {sp.latex(elem['T4_5'])} $$
    </div>

    <div class="math-container">
        <h3>6. Passage \\(R_5 \\to R_6\\) : Matrice \\(^5T_6\\) (Double décalage \\(L_{{5x}}, -L_5\\))</h3>
        $$ ^5T_6 = \\left[\\begin{{matrix}}1 & 0 & 0 & L_{{5x}}\\\\0 & C_{{\\pi/2}} & -S_{{\\pi/2}} & -L_5\\\\0 & S_{{\\pi/2}} & C_{{\\pi/2}} & 0\\\\0 & 0 & 0 & 1\\end{{matrix}}\\right] {sp.latex(elem['TA_56'])} = {sp.latex(elem['TS_56'])} {sp.latex(elem['TA_56'])} = {sp.latex(elem['T5_6'])} $$
    </div>

    <div class="math-container">
        <h3>7. Passage Poignet \\(R_6 \\to R_{{E'}} \\to R_E\\) : Matrices \\(^6T_{{E'}}\\), \\(^{{E'}}T_E\\) et \\(^6T_E\\)</h3>
        $$ ^6T_{{E'}} = \\left[\\begin{{matrix}}1 & 0 & 0 & 0\\\\0 & C_0 & -S_0 & 0\\\\0 & S_0 & C_0 & L_6\\\\0 & 0 & 0 & 1\\end{{matrix}}\\right] = {sp.latex(elem['T6_Ep'])} $$
        <br>
        $$ ^{{E'}}R_E = \\text{{Rot}}(Y, -\\frac{{\\pi}}{{2}}) \\times \\text{{Rot}}(X, \\pi) = \\left[\\begin{{matrix}}0 & 0 & -1\\\\0 & 1 & 0\\\\1 & 0 & 0\\end{{matrix}}\\right] \\left[\\begin{{matrix}}1 & 0 & 0\\\\0 & -1 & 0\\\\0 & 0 & -1\\end{{matrix}}\\right] = \\left[\\begin{{matrix}}0 & 0 & 1\\\\0 & -1 & 0\\\\1 & 0 & 0\\end{{matrix}}\\right] \\implies ^{{E'}}T_E = {sp.latex(elem['TEp_E'])} $$
        <br>
        $$ ^6T_E = ^6T_{{E'}} \\times ^{{E'}}T_E = {sp.latex(elem['T6_E'])} $$
    </div>
</body>
</html>
"""


def generer_html_passo_a_passo():
    _, T0_2, T2_4, T4_6, T0_4, T0_6, T0_E, R0_6, R0_E = calculer_modele()

    bloc_position = """
    <p><b>Forme complète (avec toutes les longueurs \\(L_0, L_1, L_{2x}, L_2, L_{3x}, L_3, L_4, L_{5x}, L_5, L_6\\) issues de l'URDF) :</b></p>
    $$ P_x = C_1\\big[(L_3 + L_4) C_{23} - L_2 S_2 + L_{2x} C_2 - L_{3x} S_{23}\\big] + (L_5 + L_6)\\big[C_1 C_5 C_{23} - S_5(C_1 C_4 S_{23} - S_1 S_4)\\big] - L_{5x}\\big[C_1 S_5 C_{23} + C_5(C_1 C_4 S_{23} - S_1 S_4)\\big] $$
    <br>
    $$ P_y = S_1\\big[(L_3 + L_4) C_{23} - L_2 S_2 + L_{2x} C_2 - L_{3x} S_{23}\\big] + (L_5 + L_6)\\big[S_1 C_5 C_{23} - S_5(S_1 C_4 S_{23} + C_1 S_4)\\big] - L_{5x}\\big[S_1 S_5 C_{23} + C_5(S_1 C_4 S_{23} + C_1 S_4)\\big] $$
    <br>
    $$ P_z = (L_0 + L_1) + L_2 C_2 + L_{2x} S_2 + (L_3 + L_4) S_{23} + L_{3x} C_{23} + (L_5 + L_6)\\big[C_4 S_5 C_{23} + C_5 S_{23}\\big] - L_{5x}\\big[S_5 S_{23} - C_4 C_5 C_{23}\\big] $$
    """

    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Multiplication MGD - Transformation Solide × Articulaire</title>
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; font-size: 14px; background-color: white; }}
        h3 {{ color: #0056b3; border-bottom: 1px solid #ccc; padding-bottom: 5px; }}
        .math-container {{ background-color: #f8f9fa; padding: 15px; border: 1px solid #dee2e6; margin-bottom: 30px; overflow-x: auto; box-shadow: 2px 2px 5px rgba(0,0,0,0.05); }}
    </style>
</head>
<body>
    <h2>Multiplication Étape par Étape du MGD — Méthode Transformation Solide × Articulaire</h2>
    <p>Cette page présente les produits matriciels intermédiaires deux à deux obtenus par la méthode <b>Transformation Solide × Transformation Articulaire</b> (sans repère intermédiaire \\(R_{{2'}}\\)), calculés via <b>Python (SymPy)</b> et rendus via <b>LaTeX / MathJax</b>.</p>
    
    <div class="math-container">
        <h3>1. Matrice \\(^0T_2 = ^0T_1 \\times ^1T_2\\)</h3>
        $$ ^0T_2 = {sp.latex(T0_2)} $$
    </div>

    <div class="math-container">
        <h3>2. Matrice \\(^2T_4 = ^2T_3 \\times ^3T_4\\)</h3>
        $$ ^2T_4 = {sp.latex(T2_4)} $$
    </div>

    <div class="math-container">
        <h3>3. Matrice \\(^4T_6 = ^4T_5 \\times ^5T_6\\)</h3>
        $$ ^4T_6 = {sp.latex(T4_6)} $$
    </div>

    <div class="math-container">
        <h3>4. Matrice \\(^0T_4 = ^0T_2 \\times ^2T_4\\)</h3>
        $$ ^0T_4 = {sp.latex(T0_4)} $$
    </div>

    <div class="math-container">
        <h3>5. Matrice \\(^0T_6 = ^0T_4 \\times ^4T_6\\)</h3>
        $$ ^0T_6 = {sp.latex(T0_6)} $$
    </div>

    <div class="math-container">
        <h3>6. Rotation du poignet (Matrice 3×3 \\(^0R_6\\))</h3>
        $$ ^0R_6 = {sp.latex(R0_6)} $$
    </div>
    
    <div class="math-container">
        <h3>7. Matrice Finale de l'effecteur \\(^0T_E = ^0T_6 \\times ^6T_E\\)</h3>
        <p><i>Note : La dernière colonne représente les équations finales de \\(P_x, P_y, P_z\\) de l'effecteur.</i></p>
        $$ ^0T_E = {sp.latex(T0_E)} $$
    </div>

    <div class="math-container">
        <h3>8. Rotation (Matrice 3×3 de l'effecteur \\(^0R_E\\))</h3>
        $$ ^0R_E = {sp.latex(R0_E)} $$
    </div>

    <div class="math-container">
        <h3>9. Position TCP (Vecteur 3×1 de l'effecteur \\(^0P_E\\))</h3>
        {bloc_position}
    </div>
</body>
</html>
"""


def generer_html_equations():
    _, _, _, _, _, _, _, R0_6, R0_E = calculer_modele()

    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Équations MGD (Transformation Solide × Articulaire) - Rotation et Position TCP</title>
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
            font-size: 18px;
            color: #333;
            background-color: white;
        }}
        h3 {{
            color: #0056b3;
            margin-top: 30px;
        }}
        .math-container {{
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #dee2e6;
            margin-bottom: 30px;
            overflow-x: auto;
        }}
    </style>
</head>
<body>

    <div class="math-container">
        <h3>Étape 1 : Décomposition de la matrice \\( ^0T_E \\)</h3>
        <p>Nous isolons le vecteur de position \\( ^0P_E \\) et la matrice de rotation (3×3) \\( ^0R_E \\) :</p>
        $$ ^0T_E = \\begin{{bmatrix}} ^0R_E & ^0P_E \\\\ 0 \\quad 0 \\quad 0 & 1 \\end{{bmatrix}} $$

        <h3>Étape 2 : Calcul du vecteur position par composition (Relation de Chasles)</h3>
        <p>Le vecteur de position final est la somme des vecteurs de position locaux (issus de chaque Transformation Solide) projetés dans le repère de base \\( R_0 \\) :</p>
        $$ ^0P_E = ^0P_1 + ^0R_1\\,^1P_2 + ^0R_2\\,^2P_3 + ^0R_3\\,^3P_4 + ^0R_4\\,^4P_5 + ^0R_5\\,^5P_6 + ^0R_6\\,^6P_E $$

        <h3>Étape 3 : Expression avec les vecteurs de translation locaux du Niryo Ned2</h3>
        <p>Grâce à la méthode <b>Transformation Solide × Transformation Articulaire</b>, chaque double décalage mécanique \\((x, y)\\) est exprimé directement dans son repère physique réel sans repère intermédiaire :</p>
        $$ ^0P_E = \\begin{{bmatrix}} 0 \\\\ 0 \\\\ L_0 \\end{{bmatrix}} + ^0R_1 \\begin{{bmatrix}} 0 \\\\ 0 \\\\ L_1 \\end{{bmatrix}} + ^0R_2 \\begin{{bmatrix}} L_{{2x}} \\\\ L_2 \\\\ 0 \\end{{bmatrix}} + ^0R_3 \\begin{{bmatrix}} L_{{3x}} \\\\ -L_3 \\\\ 0 \\end{{bmatrix}} + ^0R_4 \\begin{{bmatrix}} 0 \\\\ 0 \\\\ L_4 \\end{{bmatrix}} + ^0R_5 \\begin{{bmatrix}} L_{{5x}} \\\\ -L_5 \\\\ 0 \\end{{bmatrix}} + ^0R_6 \\begin{{bmatrix}} 0 \\\\ 0 \\\\ L_6 \\end{{bmatrix}} $$
    </div>

    <h3>Rotation du repère poignet (Matrice 3×3 complète \\(^0R_6\\)) :</h3>
    <div class="math-container">
        $$ ^0R_6 = {sp.latex(R0_6)} $$
    </div>

    <h3>Rotation (Matrice 3×3 complète \\(^0R_E\\)) :</h3>
    <div class="math-container">
        $$ ^0R_E = {sp.latex(R0_E)} $$
    </div>

    <h3>Rotation (Détail des 9 composantes \\(r_{{ij}}\\) de la matrice 3×3 \\(^0R_E\\)) :</h3>
    <div class="math-container">
        $$ ^0R_E = \\begin{{bmatrix}} r_{{11}} & r_{{12}} & r_{{13}} \\\\ r_{{21}} & r_{{22}} & r_{{23}} \\\\ r_{{31}} & r_{{32}} & r_{{33}} \\end{{bmatrix}} $$
        <br>
        $$ \\begin{{aligned}}
        r_{{11}} &= {sp.latex(R0_E[0, 0])} \\\\
        r_{{21}} &= {sp.latex(R0_E[1, 0])} \\\\
        r_{{31}} &= {sp.latex(R0_E[2, 0])} \\\\[10pt]
        r_{{12}} &= {sp.latex(R0_E[0, 1])} \\\\
        r_{{22}} &= {sp.latex(R0_E[1, 1])} \\\\
        r_{{32}} &= {sp.latex(R0_E[2, 1])} \\\\[10pt]
        r_{{13}} &= {sp.latex(R0_E[0, 2])} \\\\
        r_{{23}} &= {sp.latex(R0_E[1, 2])} \\\\
        r_{{33}} &= {sp.latex(R0_E[2, 2])}
        \\end{{aligned}} $$
    </div>

    <h3>Position TCP (Vecteur \\(^0P_E\\)) :</h3>
    <div class="math-container">
        $$ P_x = C_1\\big[(L_3 + L_4) C_{{23}} - L_2 S_2 + L_{{2x}} C_2 - L_{{3x}} S_{{23}}\\big] + (L_5 + L_6)\\big[C_1 C_5 C_{{23}} - S_5(C_1 C_4 S_{{23}} - S_1 S_4)\\big] - L_{{5x}}\\big[C_1 S_5 C_{{23}} + C_5(C_1 C_4 S_{{23}} - S_1 S_4)\\big] $$
        <br>
        $$ P_y = S_1\\big[(L_3 + L_4) C_{{23}} - L_2 S_2 + L_{{2x}} C_2 - L_{{3x}} S_{{23}}\\big] + (L_5 + L_6)\\big[S_1 C_5 C_{{23}} - S_5(S_1 C_4 S_{{23}} + C_1 S_4)\\big] - L_{{5x}}\\big[S_1 S_5 C_{{23}} + C_5(S_1 C_4 S_{{23}} + C_1 S_4)\\big] $$
        <br>
        $$ P_z = (L_0 + L_1) + L_2 C_2 + L_{{2x}} S_2 + (L_3 + L_4) S_{{23}} + L_{{3x}} C_{{23}} + (L_5 + L_6)\\big[C_4 S_5 C_{{23}} + C_5 S_{{23}}\\big] - L_{{5x}}\\big[S_5 S_{{23}} - C_4 C_5 C_{{23}}\\big] $$
    </div>

</body>
</html>
"""


def generer_html_matrice_0R6():
    elem, _, _, T4_6, T0_4, _, _, R0_6, _ = calculer_modele()
    R0_4 = T0_4[:3, :3]
    R4_6 = T4_6[:3, :3]
    R6_E = elem['T6_E'][:3, :3]

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="utf-8">
    <title>Matrice de Rotation 0R6 — Niryo Ned2 (Solide × Articulaire)</title>
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            margin: 30px auto;
            max-width: 1180px;
            padding: 0 24px;
            font-size: 15px;
            background-color: #ffffff;
            color: #222;
            line-height: 1.5;
        }}
        h2 {{
            color: #003366;
            border-bottom: 2px solid #003366;
            padding-bottom: 8px;
            margin-bottom: 10px;
        }}
        h3 {{
            color: #0056b3;
            border-bottom: 1px solid #d0d7de;
            padding-bottom: 5px;
            margin-top: 4px;
            margin-bottom: 14px;
        }}
        .subtitle {{
            color: #444;
            margin-bottom: 24px;
        }}
        .note {{
            color: #555;
            font-style: italic;
            font-size: 13.5px;
            margin: 6px 0 12px 0;
        }}
        .math-container {{
            background-color: #f8f9fa;
            padding: 20px 24px;
            border: 1px solid #dee2e6;
            border-radius: 8px;
            margin-bottom: 26px;
            overflow-x: auto;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        }}
        .capture-box {{
            background-color: #ffffff;
            border: 1.5px solid #003366;
            border-radius: 8px;
            padding: 22px 26px;
            margin-bottom: 28px;
            overflow-x: auto;
            box-shadow: 0 3px 10px rgba(0, 51, 102, 0.07);
        }}
        .capture-title {{
            font-size: 16px;
            font-weight: 700;
            color: #003366;
            margin: 0 0 12px 0;
        }}
        .axis-grid {{
            display: grid;
            grid-template-columns: 1fr;
            gap: 14px;
            margin-top: 14px;
        }}
        .axis-card {{
            background-color: #ffffff;
            border: 1px solid #dee2e6;
            border-left: 5px solid #0056b3;
            border-radius: 6px;
            padding: 12px 18px;
            overflow-x: auto;
        }}
        .axis-x {{ border-left-color: #c0392b; }}
        .axis-y {{ border-left-color: #27ae60; }}
        .axis-z {{ border-left-color: #2980b9; }}
        .axis-label {{
            font-weight: 700;
            font-size: 14px;
            margin-bottom: 6px;
        }}
        .axis-x .axis-label {{ color: #c0392b; }}
        .axis-y .axis-label {{ color: #27ae60; }}
        .axis-z .axis-label {{ color: #2980b9; }}
        @media print {{
            body {{ margin: 10px; max-width: none; }}
            .math-container, .capture-box {{ box-shadow: none; break-inside: avoid; }}
        }}
    </style>
</head>
<body>
    <h2>Matrice de Rotation \\(^0R_6\\) — Niryo Ned2 (Solide × Articulaire)</h2>
    <p class="subtitle">Sous-matrice de rotation \\(3 \\times 3\\) issue de \\(^0T_6 = ^0T_4 \\times ^4T_6\\) (repères natifs URDF, avec \\(C_i = \\cos(J_i)\\), \\(S_i = \\sin(J_i)\\), \\(C_{{23}} = \\cos(J_2 + J_3)\\) et \\(S_{{23}} = \\sin(J_2 + J_3)\\)).</p>

    <div class="capture-box">
        <div class="capture-title">1. Matrice de rotation complète \\(^0R_6\\) (3×3) — Prête pour le rapport</div>
        $$ ^0R_6 = {sp.latex(R0_6)} $$
    </div>

    <div class="math-container">
        <h3>2. Construction par produit matriciel : \\(^0R_6 = ^0R_4 \\times ^4R_6\\)</h3>
        <p class="note">Séparation entre l'orientation du porteur (\\(^0R_4\\)) et celle du poignet (\\(^4R_6\\)) :</p>
        $$ ^0R_6 = \\underbrace{{{sp.latex(R0_4)}}}_{{^0R_4 \\;(\\text{{Porteur}})}} \\times \\underbrace{{{sp.latex(R4_6)}}}_{{^4R_6 \\;(\\text{{Poignet}})}} $$
    </div>

    <div class="math-container">
        <h3>3. Détail des 9 composantes \\(r_{{ij}}\\) et vecteurs unitaires de \\(R_6\\) dans \\(R_0\\)</h3>
        $$ ^0R_6 = \\begin{{bmatrix}} \\vec{{x}}_6 & \\vec{{y}}_6 & \\vec{{z}}_6 \\end{{bmatrix}}_{{R_0}} = \\begin{{bmatrix}} r_{{11}} & r_{{12}} & r_{{13}} \\\\ r_{{21}} & r_{{22}} & r_{{23}} \\\\ r_{{31}} & r_{{32}} & r_{{33}} \\end{{bmatrix}} $$

        <div class="axis-grid">
            <div class="axis-card axis-x">
                <div class="axis-label">1ère colonne — Axe \\(^0\\vec{{x}}_6\\)</div>
                $$ \\begin{{aligned}}
                r_{{11}} &= {sp.latex(R0_6[0, 0])} \\\\
                r_{{21}} &= {sp.latex(R0_6[1, 0])} \\\\
                r_{{31}} &= {sp.latex(R0_6[2, 0])}
                \\end{{aligned}} $$
            </div>

            <div class="axis-card axis-y">
                <div class="axis-label">2ème colonne — Axe \\(^0\\vec{{y}}_6\\)</div>
                $$ \\begin{{aligned}}
                r_{{12}} &= {sp.latex(R0_6[0, 1])} \\\\
                r_{{22}} &= {sp.latex(R0_6[1, 1])} \\\\
                r_{{32}} &= {sp.latex(R0_6[2, 1])}
                \\end{{aligned}} $$
            </div>

            <div class="axis-card axis-z">
                <div class="axis-label">3ème colonne — Axe \\(^0\\vec{{z}}_6\\) (axe de rotation de \\(J_6\\), utilisé dans \\(J_\\omega\\) et \\(^0R_6\\,^6P_E\\))</div>
                $$ \\begin{{aligned}}
                r_{{13}} &= {sp.latex(R0_6[0, 2])} \\\\
                r_{{23}} &= {sp.latex(R0_6[1, 2])} \\\\
                r_{{33}} &= {sp.latex(R0_6[2, 2])}
                \\end{{aligned}} $$
            </div>
        </div>
    </div>

    <div class="math-container">
        <h3>4. Lien avec la matrice finale de l'effecteur \\(^0R_E\\)</h3>
        <p class="note">La matrice \\(^0R_E\\) s'obtient directement par permutation et changement de signe des colonnes de \\(^0R_6\\) via la rotation fixe \\(^6R_E\\) :</p>
        $$ ^0R_E = ^0R_6 \\times ^6R_E = ^0R_6 \\times {sp.latex(R6_E)} = \\begin{{bmatrix}} ^0\\vec{{z}}_6 & -^0\\vec{{y}}_6 & ^0\\vec{{x}}_6 \\end{{bmatrix}} $$
    </div>
</body>
</html>
"""


if __name__ == "__main__":
    dossiers = glob.glob(r"D:\NIRYO\Documentation\*calculos*")
    if dossiers:
        dossier_visu = os.path.join(dossiers[0], "Solide_Articulaire")
        os.makedirs(dossier_visu, exist_ok=True)
        f1 = os.path.join(dossier_visu, "matrices_elementaires_solide_articulaire.html")
        f2 = os.path.join(dossier_visu, "multiplication_etape_par_etape_solide_articulaire.html")
        f3 = os.path.join(dossier_visu, "equations_mgd_solide_articulaire.html")
        f4 = os.path.join(dossier_visu, "matrice_0R6_solide_articulaire.html")

        with open(f1, "w", encoding="utf-8") as f:
            f.write(generer_html_matrices_elementaires())
        with open(f2, "w", encoding="utf-8") as f:
            f.write(generer_html_passo_a_passo())
        with open(f3, "w", encoding="utf-8") as f:
            f.write(generer_html_equations())
        with open(f4, "w", encoding="utf-8") as f:
            f.write(generer_html_matrice_0R6())

        # Copie également le script générateur dans le sous-dossier Solide_Articulaire
        dst_script = os.path.join(dossier_visu, "Generer_HTML_Solide_Articulaire.py")
        if os.path.abspath(__file__) != os.path.abspath(dst_script):
            shutil.copyfile(__file__, dst_script)

        print("Les 4 fichiers HTML ont été générés avec succès dans :", dossier_visu)
        print(" -", os.path.basename(f1))
        print(" -", os.path.basename(f2))
        print(" -", os.path.basename(f3))
        print(" -", os.path.basename(f4))

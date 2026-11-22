"""
Script de génération HTML (LaTeX / MathJax) des équations de position (Px, Py, Pz)
et de leurs dérivées partielles par rapport à chaque articulation J1..J6
(sous-matrice Jacobienne de translation Jv du Niryo Ned2).
"""

import glob
import os
import sympy as sp

# 1. Variables articulaires et longueurs symboliques (avec noms LaTeX propres)
J1, J2, J3, J4, J5, J6 = sp.symbols('J1 J2 J3 J4 J5 J6')
articulations = [J1, J2, J3, J4, J5, J6]

L0, L1, L2x, L2, L3x, L3, L4, L5x, L5, L6 = sp.symbols(
    'L_0 L_1 L_{2x} L_2 L_{3x} L_3 L_4 L_{5x} L_5 L_6'
)

# 2. Définition directe des matrices homogènes simplifiées (Solide × Articulaire)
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

T0_E = T0_1 * T1_2 * T2_3 * T3_4 * T4_5 * T5_6 * T6_Ep * TEp_E

# 3. Extraction et regroupement trigonométrique (J2 + J3)
Px = sp.trigsimp(T0_E[0, 3])
Py = sp.trigsimp(T0_E[1, 3])
Pz = sp.trigsimp(T0_E[2, 3])

# 4. Formatage compact LaTeX : C_i, S_i, C_{23}, S_{23} et longueurs regroupées
C1, S1, C2, S2, C3, S3, C4, S4, C5, S5, C6, S6, C23, S23 = sp.symbols(
    'C_1 S_1 C_2 S_2 C_3 S_3 C_4 S_4 C_5 S_5 C_6 S_6 C_{23} S_{23}'
)
L01, L34, L56 = sp.symbols('L01 L34 L56')

latex_names = {
    L01: r'(L_0 + L_1)',
    L34: r'(L_3 + L_4)',
    L56: r'(L_5 + L_6)',
}


def to_latex(expr):
    return sp.latex(expr, symbol_names=latex_names)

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
    """Remplace cos/sin par C_i/S_i/C_{23}/S_{23} et regroupe (L_0+L_1), (L_3+L_4), (L_5+L_6)."""
    e = expr.subs(subs_compact)
    e = sp.expand(sp.expand(e).subs({L1: L01 - L0, L4: L34 - L3, L6: L56 - L5}))
    return sp.collect(e, [C1, S1, C23, S23, C4, S4, C5, S5])


def generer_html():
    Px_fmt = formatar_compacto(Px)
    Py_fmt = formatar_compacto(Py)
    Pz_fmt = formatar_compacto(Pz)

    deriv_Px = [formatar_compacto(sp.diff(Px, j)) for j in articulations]
    deriv_Py = [formatar_compacto(sp.diff(Py, j)) for j in articulations]
    deriv_Pz = [formatar_compacto(sp.diff(Pz, j)) for j in articulations]
    Jv = sp.Matrix([deriv_Px, deriv_Py, deriv_Pz])

    blocs_derivadas = []
    notes = {
        1: "On remarque que \\(\\frac{\\partial P_x}{\\partial J_1} = -P_y\\), \\(\\frac{\\partial P_y}{\\partial J_1} = +P_x\\) et \\(\\frac{\\partial P_z}{\\partial J_1} = 0\\) (rotation pure autour de l'axe vertical \\(Z_0\\)).",
        2: "Dérivation en chaîne sur \\(J_2\\) : \\(\\frac{\\partial C_2}{\\partial J_2} = -S_2\\), \\(\\frac{\\partial S_2}{\\partial J_2} = +C_2\\), \\(\\frac{\\partial C_{23}}{\\partial J_2} = -S_{23}\\) et \\(\\frac{\\partial S_{23}}{\\partial J_2} = +C_{23}\\).",
        3: "Les termes dépendant uniquement de \\(J_2\\) disparaissent ; seuls subsistent les termes en \\(C_{23}\\) et \\(S_{23}\\).",
        4: "Seuls les termes contenant \\(C_4\\) et \\(S_4\\) (à partir du poignet) dépendent de \\(J_4\\).",
        5: "Seuls les termes contenant \\(C_5\\) et \\(S_5\\) (longueurs \\(L_{5x}\\) et \\(L_5 + L_6\\)) dépendent de \\(J_5\\).",
        6: "La rotation \\(J_6\\) s'effectue autour de l'axe \\(Z_6\\) passant directement par le centre de l'effecteur \\(O_E\\) : la position \\((P_x, P_y, P_z)\\) ne varie pas.",
    }

    for i in range(1, 7):
        idx = i - 1
        bloc = f"""
    <div class="math-container">
        <h3>{i}. Dérivées partielles par rapport à \\(J_{i}\\)</h3>
        <p class="note">{notes[i]}</p>
        $$ \\begin{{aligned}}
        \\frac{{\\partial P_x}}{{\\partial J_{i}}} &= {to_latex(deriv_Px[idx])} \\\\[8pt]
        \\frac{{\\partial P_y}}{{\\partial J_{i}}} &= {to_latex(deriv_Py[idx])} \\\\[8pt]
        \\frac{{\\partial P_z}}{{\\partial J_{i}}} &= {to_latex(deriv_Pz[idx])}
        \\end{{aligned}} $$
    </div>"""
        blocs_derivadas.append(bloc)

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="utf-8">
    <title>Modèle Cinématique Direct (MCD) — Dérivées Partielles de Px, Py, Pz</title>
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 30px;
            font-size: 15px;
            background-color: white;
            color: #222;
            line-height: 1.5;
        }}
        h2 {{
            color: #003366;
            border-bottom: 2px solid #003366;
            padding-bottom: 8px;
        }}
        h3 {{
            color: #0056b3;
            border-bottom: 1px solid #ccc;
            padding-bottom: 5px;
            margin-top: 5px;
        }}
        .note {{
            color: #555;
            font-style: italic;
            font-size: 13.5px;
            margin-bottom: 12px;
        }}
        .math-container {{
            background-color: #f8f9fa;
            padding: 16px 22px;
            border: 1px solid #dee2e6;
            border-radius: 6px;
            margin-bottom: 24px;
            overflow-x: auto;
            box-shadow: 2px 2px 5px rgba(0,0,0,0.04);
        }}
    </style>
</head>
<body>
    <h2>Modèle Cinématique Direct (MCD) — Dérivées Partielles Symboliques de \\(P_x, P_y, P_z\\)</h2>
    <p>Calcul symbolique pur (sans substitution numérique) des dérivées partielles du vecteur position \\(^0P_E\\) par rapport à chaque variable articulaire \\(J_1 \\dots J_6\\), formant la sous-matrice Jacobienne de translation \\(J_v(q)\\) (\\(3 \\times 6\\)) du robot <b>Niryo Ned2</b> (méthode <i>Transformation Solide × Transformation Articulaire</i>).</p>

    <div class="math-container">
        <h3>Rappel — Définition de la Jacobienne de translation \\(J_v(q)\\)</h3>
        $$ \\begin{{bmatrix}} \\dot{{P}}_x \\\\ \\dot{{P}}_y \\\\ \\dot{{P}}_z \\end{{bmatrix}} = J_v(q)\\,\\dot{{q}} =
        \\begin{{bmatrix}}
            \\frac{{\\partial P_x}}{{\\partial J_1}} & \\frac{{\\partial P_x}}{{\\partial J_2}} & \\frac{{\\partial P_x}}{{\\partial J_3}} & \\frac{{\\partial P_x}}{{\\partial J_4}} & \\frac{{\\partial P_x}}{{\\partial J_5}} & \\frac{{\\partial P_x}}{{\\partial J_6}} \\\\[6pt]
            \\frac{{\\partial P_y}}{{\\partial J_1}} & \\frac{{\\partial P_y}}{{\\partial J_2}} & \\frac{{\\partial P_y}}{{\\partial J_3}} & \\frac{{\\partial P_y}}{{\\partial J_4}} & \\frac{{\\partial P_y}}{{\\partial J_5}} & \\frac{{\\partial P_y}}{{\\partial J_6}} \\\\[6pt]
            \\frac{{\\partial P_z}}{{\\partial J_1}} & \\frac{{\\partial P_z}}{{\\partial J_2}} & \\frac{{\\partial P_z}}{{\\partial J_3}} & \\frac{{\\partial P_z}}{{\\partial J_4}} & \\frac{{\\partial P_z}}{{\\partial J_5}} & \\frac{{\\partial P_z}}{{\\partial J_6}}
        \\end{{bmatrix}}
        \\begin{{bmatrix}} \\dot{{J}}_1 \\\\ \\dot{{J}}_2 \\\\ \\dot{{J}}_3 \\\\ \\dot{{J}}_4 \\\\ \\dot{{J}}_5 \\\\ \\dot{{J}}_6 \\end{{bmatrix}} $$
    </div>

    <div class="math-container">
        <h3>Équations de position de départ (MGD)</h3>
        <p class="note">Avec \\(C_i = \\cos(J_i)\\), \\(S_i = \\sin(J_i)\\), \\(C_{{23}} = \\cos(J_2 + J_3)\\) et \\(S_{{23}} = \\sin(J_2 + J_3)\\).</p>
        $$ \\begin{{aligned}}
        P_x &= {to_latex(Px_fmt)} \\\\[8pt]
        P_y &= {to_latex(Py_fmt)} \\\\[8pt]
        P_z &= {to_latex(Pz_fmt)}
        \\end{{aligned}} $$
    </div>

    {"".join(blocs_derivadas)}

    <div class="math-container">
        <h3>Matrice Jacobienne de translation complète \\(J_v(q)\\) (\\(3 \\times 6\\))</h3>
        <p class="note">Faites défiler horizontalement si nécessaire pour visualiser les 6 colonnes.</p>
        $$ J_v(q) = {to_latex(Jv)} $$
    </div>
</body>
</html>
"""
    return html


if __name__ == "__main__":
    dossiers = glob.glob(r"D:\NIRYO\Documentation\*calculos*")
    if dossiers:
        dossier_visu = os.path.join(dossiers[0], "MCD")
        os.makedirs(dossier_visu, exist_ok=True)
        out_html = os.path.join(dossier_visu, "derivadas_cinematique_PxPyPz.html")
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(generer_html())
        print("Fichier HTML généré avec succès :", out_html)
    else:
        print("Erreur : dossier 'Visualizaçao calculos' introuvable dans D:\\NIRYO\\Documentation")

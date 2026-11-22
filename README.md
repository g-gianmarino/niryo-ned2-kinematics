# 🤖 Niryo Ned 2 — Exact 6-DOF Kinematic Modeling (MGD & MCD) & Hardware Validation

> **🇬🇧 English** | [🇧🇷 Português abaixo](#-modelagem-cinemática-exata-mgd--mcd-e-validação-experimental--niryo-ned-2)

Exact analytical **Forward Kinematics (MGD — Modèle Géométrique Direct)** and **Differential Kinematics / Translational Jacobian (MCD — Modèle Cinématique Direct)** for the 6-DOF **Niryo Ned 2** collaborative robotic manipulator, derived directly from the official URDF geometry using the **Solid × Joint Transformation (*Transformation Solide × Transformation Articulaire*)** method and experimentally validated on the physical robot via Python (`pyniryo2`).

---

## ✨ Key Engineering Highlights

* **Exact URDF Kinematic Chain (*Solide × Articulaire*):**
  * Models the **true mechanical geometry** of the Niryo Ned 2 directly from [`niryo_ned2.urdf.xacro`](niryo_ned2.urdf.xacro), preserving all real physical offsets — including the shoulder offset ($`L_{2x} = 12.0\text{ mm}`$), elbow offset ($`L_{3x} = 32.5\text{ mm}`$), and **non-spherical wrist offset** ($`L_{5x} = 9.25\text{ mm}`$).
  * Each link transformation is systematically decomposed as $`{}^{i-1}T_i = T_{\text{Solide}} \times T_{\text{Articulaire}}(J_i)`$, eliminating approximation errors introduced by simplified spherical-wrist DH models.
* **Symbolic Forward Kinematics & Interactive GUI (MGD):**
  * Automated symbolic matrix multiplication and trigonometric simplification via **SymPy**, exported to interactive **LaTeX / MathJax HTML** documents (elementary matrices, step-by-step products, $`{}^0R_6`$, $`{}^0R_E`$, and closed-form $`P_x, P_y, P_z`$).
  * Desktop **Tkinter GUI (IHM)** for rapid evaluation of 3D TCP position (X, Y, Z) and **Roll-Pitch-Yaw (RPY)** orientation from joint angles (J1 … J6).
* **Differential Kinematics — Symbolic Translational Jacobian (MCD):**
  * Pure symbolic partial differentiation of the exact TCP position vector $`{}^0P_E`$ with respect to all 6 joints (J1 … J6), yielding the 3 × 6 translational Jacobian submatrix $`J_v(q)`$ where $`\dot{P}_E = J_v(q)\,\dot{q}`$, exported as clean LaTeX/MathJax HTML documentation.
* **Hardware-in-the-Loop Validation & Metrology:**
  * Real-time validation on the physical **Niryo Ned 2** over TCP/IP (`pyniryo2`), comparing theoretical MGD **position (mm)** and **Roll-Pitch-Yaw orientation (deg/rad)** against live encoder telemetry and onboard URDF pose computation.
  * Statistical joint repeatability analysis (N = 30 bidirectional cycles) with Gaussian normal distribution fitting (`scipy.stats`, `matplotlib`).

---

## 📐 Exact Geometric & Kinematic Model (*Solide × Articulaire*)

### Physical Link Parameters (URDF — Niryo Ned 2)

| Parameter | $`L_0`$ | $`L_1`$ | $`L_{2x}`$ | $`L_2`$ | $`L_{3x}`$ | $`L_3`$ | $`L_4`$ | $`L_{5x}`$ | $`L_5`$ | $`L_6`$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value (mm)** | `101.3` | `65.0` | `12.0` | `221.0` | `32.5` | `65.0` | `170.0` | `9.25` | `19.7` | `113.5` |

### Elementary Transformations (Solid × Joint)

$$
{}^{i-1}T_i = T_{\text{Solide}} \times T_{\text{Articulaire}}(J_i)
$$

| Transformation | Fixed Solid Rotation | Fixed Solid Translation $`(t_x, t_y, t_z)`$ | Joint Rotation |
| :---: | :---: | :---: | :---: |
| $`{}^0T_1`$ | Identity | $`(0,\; 0,\; L_0)`$ | $`R_Z(J_1)`$ |
| $`{}^1T_2`$ | $`R_X(+\pi/2)`$ | $`(0,\; 0,\; L_1)`$ | $`R_Z(J_2)`$ |
| $`{}^2T_3`$ | $`R_Z(+\pi/2)`$ | $`(L_{2x},\; L_2,\; 0)`$ | $`R_Z(J_3)`$ |
| $`{}^3T_4`$ | $`R_X(+\pi/2)`$ | $`(L_{3x},\; -L_3,\; 0)`$ | $`R_Z(J_4)`$ |
| $`{}^4T_5`$ | $`R_X(-\pi/2)`$ | $`(0,\; 0,\; L_4)`$ | $`R_Z(J_5)`$ |
| $`{}^5T_6`$ | $`R_X(+\pi/2)`$ | $`(L_{5x},\; -L_5,\; 0)`$ | $`R_Z(J_6)`$ |
| $`{}^6T_E`$ | $`R_Y(-\pi/2)\,R_X(\pi)`$ | $`(0,\; 0,\; L_6)`$ | Fixed Tool Frame |

### Differential Kinematics (MCD — Translational Jacobian)

$$
\begin{bmatrix} \dot{P}_x \\ \dot{P}_y \\ \dot{P}_z \end{bmatrix} = J_v(q)\,\dot{q} =
\begin{bmatrix}
\frac{\partial P_x}{\partial J_1} & \frac{\partial P_x}{\partial J_2} & \frac{\partial P_x}{\partial J_3} & \frac{\partial P_x}{\partial J_4} & \frac{\partial P_x}{\partial J_5} & \frac{\partial P_x}{\partial J_6} \\[4pt]
\frac{\partial P_y}{\partial J_1} & \frac{\partial P_y}{\partial J_2} & \frac{\partial P_y}{\partial J_3} & \frac{\partial P_y}{\partial J_4} & \frac{\partial P_y}{\partial J_5} & \frac{\partial P_y}{\partial J_6} \\[4pt]
\frac{\partial P_z}{\partial J_1} & \frac{\partial P_z}{\partial J_2} & \frac{\partial P_z}{\partial J_3} & \frac{\partial P_z}{\partial J_4} & \frac{\partial P_z}{\partial J_5} & \frac{\partial P_z}{\partial J_6}
\end{bmatrix}
\begin{bmatrix} \dot{J}_1 \\ \dot{J}_2 \\ \dot{J}_3 \\ \dot{J}_4 \\ \dot{J}_5 \\ \dot{J}_6 \end{bmatrix}
$$

---

## 📂 Repository Structure

```text
├── Códigos_python/
│   ├── MGD/
│   │   └── Solided_Articulaire/                  # Exact URDF Forward Kinematics (Solide × Articulaire)
│   │       ├── Calcule_Solide_x_Articulaire.py   # Symbolic FK + Interactive Tkinter GUI (XYZ + RPY)
│   │       └── Comparacao_posicoes_Solide_Articulaire.py  # Physical Niryo Ned 2 validation (Position & RPY)
│   ├── MCD/                                      # Differential Kinematics (Modèle Cinématique Direct)
│   │   ├── Derivation_PxPyPz.py                  # Pure symbolic partial derivatives (dP/dJi) via SymPy
│   │   └── gerar_html_derivadas.py               # Generates MathJax HTML report for Jacobian Jv(q)
│   ├── gerar_html_solide_articulaire.py          # Generates all 4 MathJax HTML symbolic MGD reports
│   └── teste_precisao_juntas.py                  # Statistical joint repeatability & Gaussian analysis
├── Documentation/
│   └── Visualização calculos/
│       ├── Solide_Articulaire/                   # Interactive MathJax HTML outputs for exact MGD
│       │   ├── matrices_elementaires_solide_articulaire.html
│       │   ├── multiplicacao_passo_a_passo_solide_articulaire.html
│       │   ├── matrice_0R6_solide_articulaire.html
│       │   └── equations_mgd_solide_articulaire.html
│       └── MCD/                                  # Interactive MathJax HTML output for Jacobian Jv(q)
│           └── derivadas_cinematique_PxPyPz.html
├── niryo_ned2.urdf.xacro                         # Official URDF/Xacro kinematic model reference
└── requirements.txt                              # Python dependencies
```

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Forward Kinematics GUI (MGD — XYZ & RPY)
```bash
python "Códigos_python/MGD/Solided_Articulaire/Calcule_Solide_x_Articulaire.py"
```

### 3. Compute Symbolic Translational Jacobian Derivatives (MCD)
```bash
python "Códigos_python/MCD/Derivation_PxPyPz.py"
```

### 4. Regenerate MathJax HTML Mathematical Reports
```bash
python "Códigos_python/gerar_html_solide_articulaire.py"
python "Códigos_python/MCD/gerar_html_derivadas.py"
```

---
---

# 🇧🇷 Modelagem Cinemática Exata (MGD & MCD) e Validação Experimental — Niryo Ned 2

Modelagem analítica exata da **Cinemática Direta (MGD)** e da **Cinemática Diferencial / Jacobiana de Translação (MCD)** para o braço robótico colaborativo de 6 graus de liberdade **Niryo Ned 2**, derivada diretamente da geometria real do URDF oficial pelo método **Transformação Sólida × Transformação Articular (*Solide × Articulaire*)** e validada experimentalmente no robô físico via Python (`pyniryo2`).

## ✨ Destaques Técnicos do Projeto

* **Modelo Cinemático Fiel ao URDF Real (*Solide × Articulaire*):**
  * Reproduz com exatidão a geometria real do Niryo Ned 2 ([`niryo_ned2.urdf.xacro`](niryo_ned2.urdf.xacro)), incluindo todos os deslocamentos mecânicos reais: ombro ($`L_{2x} = 12{,}0\text{ mm}`$), cotovelo ($`L_{3x} = 32{,}5\text{ mm}`$) e **punho não-esférico** ($`L_{5x} = 9{,}25\text{ mm}`$).
  * Elimina as aproximações geométricas de modelos simplificados ao decompor cada junta em $`{}^{i-1}T_i = T_{\text{Solide}} \times T_{\text{Articulaire}}(J_i)`$.
* **Cinemática Direta Simbólica e Interface Gráfica (MGD):**
  * Multiplicação simbólica e simplificação trigonométrica automatizada via **SymPy**, com geração de relatórios interativos em **HTML + LaTeX / MathJax**.
  * Interface gráfica interativa (**Tkinter IHM**) para cálculo instantâneo de posição (X, Y, Z) e orientação **Roll-Pitch-Yaw (RPY)** a partir de (J1 … J6).
* **Cinemática Diferencial — Jacobiana de Translação Simbólica (MCD):**
  * Cálculo simbólico puro das derivadas parciais de $`P_x, P_y, P_z`$ em relação a cada junta (J1 … J6), formando a submatriz Jacobiana de translação $`J_v(q)`$ (3 × 6) que relaciona velocidades articulares e velocidade linear do efetuador ($`\dot{P}_E = J_v(q)\,\dot{q}`$).
* **Validação no Robô Físico e Metrologia:**
  * Validação *Hardware-in-the-Loop* via `pyniryo2` comparando posição (mm) e orientação RPY (graus/rad) calculadas pelo modelo com a telemetria real dos encoders do Niryo Ned 2.
  * Ensaio estatístico de repetibilidade articular (N = 30 ciclos) com ajuste de curva Gaussiana (`scipy.stats` e `matplotlib`).

---

## 👤 Author / Autor

**Gustavo Gianmarino**
* 🐙 GitHub: [@g-gianmarino](https://github.com/g-gianmarino)
* 📧 Email: [gustavogianm@gmail.com](mailto:gustavogianm@gmail.com)

# 🤖 Niryo Ned 2 — 6-DOF Kinematic Modeling (MGD, MCD, MGI), Low-Level ROS Control & Hardware Validation

> **🇬🇧 English** | [🇧🇷 Português abaixo](#-modelagem-cinemática-6-gdl-mgd-mcd-mgi-controle-ros-e-validação-experimental--niryo-ned-2)

Complete analytical modeling, low-level ROS velocity trajectory control, and hardware-in-the-loop experimental validation of the 6-DOF **Niryo Ned 2** collaborative robotic manipulator — covering **Exact URDF Forward Kinematics (MGD)**, **Full 6 × 6 Differential Kinematics / Jacobian (MCD)**, **3D Cartesian Trajectory Execution (MGI)**, and **Joint & Cartesian Repeatability Metrology** in Python (`SymPy`, `NumPy`, `SciPy`, `pyniryo2`, `roslibpy`).

---

## ✨ Key Engineering Highlights

* **Exact URDF Forward Kinematics (*Transformation Solide × Transformation Articulaire* — MGD):**
  * Models the **true mechanical geometry** directly from [`niryo_ned2.urdf.xacro`](niryo_ned2.urdf.xacro), preserving all physical offsets — shoulder ($`L_{2x} = 12.0\text{ mm}`$), elbow ($`L_{3x} = 32.5\text{ mm}`$), and **non-spherical wrist** ($`L_{5x} = 9.25\text{ mm}`$).
  * Automated symbolic matrix derivation via **SymPy** exported to interactive **LaTeX / MathJax HTML** sheets, plus a desktop **Tkinter GUI (IHM)** computing 3D position (X, Y, Z) and **Roll-Pitch-Yaw (RPY)** orientation.
* **Full 6 × 6 Differential Kinematics & Velocity Control (MCD):**
  * Symbolic and numerical derivation of the full 6 × 6 kinematic screw Jacobian $`{}^0J_E(q)`$ (angular block $`{}^0J_\omega`$ + translational block $`{}^0J_v`$) with an interactive **Tkinter GUI** (verified on the unitary velocity test $`\dot{J}_i = 1\text{ rad/s}`$ at $`J = 0^\circ`$: $`{}^0\omega_E = [2, -3, 1]^T\text{ rad/s}`$, $`{}^0v_E = [-313.75, 370.95, 881.60]^T\text{ mm/s}`$).
  * **Low-level ROS bypass (`roslibpy`):** Bypasses MoveIt!'s automatic speed retiming by publishing custom **trapezoidal velocity profiles** (3 kinematic modes) directly to `/niryo_robot_follow_joint_trajectory_controller/command`.
  * **50 Hz Experimental Validation & LOESS Differentiation:** Captures native `/joint_states` at 50 Hz, computes zero-phase local quadratic regression (**LOESS**) derivatives $`\dot{q}(t)`$, and validates analytical Jacobian TCP velocity $`\|\mathbf{v}^J\|`$ against real Niryo telemetry $`\|\mathbf{v}^{\text{Niryo}}\|`$ with automated CSV logs and plots.
* **3D Cartesian Motion & Continuous Trajectories (MGI):**
  * Interactive Cartesian positioning (`Aller_XYZ_Angles_Reels.py`) with automatic reachable RPY orientation search and real encoder readback.
  * Continuous 3D **circular and elliptical trajectory generator** (`Trajectoire_Cercle_XYZ.py`) in horizontal (XY), vertical (YZ/XZ), or arbitrary tilted 3D planes with automatic gripper alignment and 50 Hz encoder logging.
* **Hardware Metrology & Worst-Case Cartesian Repeatability:**
  * Statistical joint precision & repeatability benchmarking ($`N = 30`$ bidirectional cycles) with Gaussian PDF fitting (`scipy.stats`).
  * Full worst-case **Cartesian error propagation** across all $`2^6 = 64`$ joint-error sign combinations (`Etude_Repetabilite_Cartesienne.py`), plotting the XY dispersion circle and 3D error cloud.

---

## 🏗️ Low-Level ROS Kinematic Control Architecture

To enforce exact joint velocities in rad/s (which standard `move_joints()` overrides via MoveIt!), the control pipeline streams time-parameterized trapezoidal trajectories directly to `ros_control` via `roslibpy` and validates the analytical Jacobian against 50 Hz `/joint_states` feedback:

![Low-Level ROS Kinematic Control Architecture — Niryo Ned 2](Documentation/Visualisation_Calculs/MCD/Schema_Commande_Cinematique_Ned2.png)

---

## 📐 Exact Geometric & Kinematic Model (*Solide × Articulaire*)

### Physical Link Parameters (URDF — Niryo Ned 2)

| Parameter | $`L_0`$ | $`L_1`$ | $`L_{2x}`$ | $`L_2`$ | $`L_{3x}`$ | $`L_3`$ | $`L_4`$ | $`L_{5x}`$ | $`L_5`$ | $`L_6`$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value (mm)** | `101.3` | `65.0` | `12.0` | `221.0` | `32.5` | `65.0` | `170.0` | `9.25` | `19.7` | `113.5` |

### Elementary Transformations (Solid × Joint)

```math
{}^{i-1}T_i = T_{\text{Solide}} \times T_{\text{Articulaire}}(J_i)
```

| Transformation | Fixed Solid Rotation | Fixed Solid Translation $`(t_x, t_y, t_z)`$ | Joint Rotation |
| :---: | :---: | :---: | :---: |
| $`{}^0T_1`$ | Identity | $`(0,\; 0,\; L_0)`$ | $`R_Z(J_1)`$ |
| $`{}^1T_2`$ | $`R_X(+\pi/2)`$ | $`(0,\; 0,\; L_1)`$ | $`R_Z(J_2)`$ |
| $`{}^2T_3`$ | $`R_Z(+\pi/2)`$ | $`(L_{2x},\; L_2,\; 0)`$ | $`R_Z(J_3)`$ |
| $`{}^3T_4`$ | $`R_X(+\pi/2)`$ | $`(L_{3x},\; -L_3,\; 0)`$ | $`R_Z(J_4)`$ |
| $`{}^4T_5`$ | $`R_X(-\pi/2)`$ | $`(0,\; 0,\; L_4)`$ | $`R_Z(J_5)`$ |
| $`{}^5T_6`$ | $`R_X(+\pi/2)`$ | $`(L_{5x},\; -L_5,\; 0)`$ | $`R_Z(J_6)`$ |
| $`{}^6T_E`$ | $`R_Y(-\pi/2)\,R_X(\pi)`$ | $`(0,\; 0,\; L_6)`$ | Fixed Tool Frame |

### Differential Kinematics (MCD — Full 6 × 6 Jacobian)

```math
\begin{bmatrix} {}^0\omega_E \\[4pt] {}^0v_E \end{bmatrix}
= {}^0J_E(q)\,\dot{q}
= \begin{bmatrix} {}^0J_\omega(q) \\[4pt] {}^0J_v(q) \end{bmatrix} \dot{q}
= \begin{bmatrix}
{}^0z_1 & {}^0z_2 & {}^0z_3 & {}^0z_4 & {}^0z_5 & {}^0z_6 \\[6pt]
\dfrac{\partial P_E}{\partial J_1} & \dfrac{\partial P_E}{\partial J_2} & \dfrac{\partial P_E}{\partial J_3} & \dfrac{\partial P_E}{\partial J_4} & \dfrac{\partial P_E}{\partial J_5} & \dfrac{\partial P_E}{\partial J_6}
\end{bmatrix}
\begin{bmatrix} \dot{J}_1 \\ \dot{J}_2 \\ \dot{J}_3 \\ \dot{J}_4 \\ \dot{J}_5 \\ \dot{J}_6 \end{bmatrix}
```

---

## 📂 Repository Structure

```text
├── Codes_Python/
│   ├── MGD/
│   │   └── Solide_Articulaire/                   # Exact URDF Forward Kinematics (Solide × Articulaire)
│   │       ├── Calcul_Solide_x_Articulaire.py    # Symbolic FK + Interactive Tkinter GUI (XYZ & RPY)
│   │       ├── Aller_Min_Max_Articulations.py    # Physical joint-limit sweep & FK pose validation
│   │       └── Etude_Repetabilite_Cartesienne.py # Worst-case Cartesian repeatability (2^6 = 64 cases)
│   ├── MCD/                                      # Differential Kinematics (Modèle Cinématique Direct)
│   │   ├── Calcul_MCD_0JE_IHM.py                 # Full 6x6 Jacobian 0_J_E(q) + Interactive Tkinter GUI
│   │   ├── Cinematique_Directe.py                # Low-level roslibpy trapezoidal control & 50 Hz validation
│   │   ├── Derivation_PxPyPz.py                  # Pure symbolic partial derivatives (dP/dJi) via SymPy
│   │   └── Generer_HTML_Derivees.py              # Generates MathJax HTML report for Jacobian Jv(q)
│   ├── MGI/                                      # Cartesian Positioning & 3D Trajectories (Real Robot)
│   │   ├── Aller_XYZ_Angles_Reels.py             # Interactive XYZ command with auto reachable RPY search
│   │   └── Trajectoire_Cercle_XYZ.py             # Continuous 3D circular/elliptical trajectories + 50 Hz CSV
│   ├── HTML/
│   │   └── Generer_HTML_Solide_Articulaire.py    # Generates all 4 MathJax HTML symbolic MGD reports
│   └── Test_Precision_Articulations.py           # Statistical joint repeatability & Gaussian analysis
├── Documentation/
│   └── Visualisation_Calculs/
│       ├── Solide_Articulaire/                   # Interactive MathJax HTML outputs for exact MGD
│       │   ├── matrices_elementaires_solide_articulaire.html
│       │   ├── multiplication_etape_par_etape_solide_articulaire.html
│       │   ├── matrice_0R6_solide_articulaire.html
│       │   └── equations_mgd_solide_articulaire.html
│       └── MCD/                                  # MCD MathJax report, architecture diagram & CSV logs
│           ├── derivees_cinematique_PxPyPz.html
│           ├── Schema_Commande_Cinematique_Ned2.png
│           └── Validation_Jacobienne_*.csv
├── niryo_ned2.urdf.xacro                         # Official URDF/Xacro kinematic model reference
└── requirements.txt                              # Python dependencies
```

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Interactive Forward Kinematics GUI (MGD — XYZ & RPY)
```bash
python Codes_Python/MGD/Solide_Articulaire/Calcul_Solide_x_Articulaire.py
```

### 3. Interactive Full 6 × 6 Jacobian GUI (MCD — Angular & Linear Velocity)
```bash
python Codes_Python/MCD/Calcul_MCD_0JE_IHM.py
```

### 4. Worst-Case Cartesian Repeatability Analysis (2⁶ = 64 Combinations)
```bash
python Codes_Python/MGD/Solide_Articulaire/Etude_Repetabilite_Cartesienne.py
```

### 5. Low-Level ROS Velocity Control & 50 Hz Validation (Physical Robot)
```bash
python Codes_Python/MCD/Cinematique_Directe.py
```

### 6. Regenerate Symbolic MathJax HTML Reports
```bash
python Codes_Python/HTML/Generer_HTML_Solide_Articulaire.py
python Codes_Python/MCD/Generer_HTML_Derivees.py
```

---
---

# 🇧🇷 Modelagem Cinemática 6-GDL (MGD, MCD, MGI), Controle ROS e Validação Experimental — Niryo Ned 2

Modelagem analítica completa, controle de velocidade em baixo nível via ROS e validação experimental *Hardware-in-the-Loop* do manipulador robótico colaborativo de 6 graus de liberdade **Niryo Ned 2** — abrangendo **Cinemática Direta exata do URDF (MGD)**, **Cinemática Diferencial / Jacobiana 6 × 6 completa (MCD)**, **Trajetórias Cartesianas 3D (MGI)** e **Metrologia de Repetibilidade Articular e Cartesiana** em Python (`SymPy`, `NumPy`, `SciPy`, `pyniryo2`, `roslibpy`).

## ✨ Destaques Técnicos do Projeto

* **Cinemática Direta Fiel ao URDF Real (*Solide × Articulaire* — MGD):**
  * Reproduz com exatidão a geometria real do Niryo Ned 2 ([`niryo_ned2.urdf.xacro`](niryo_ned2.urdf.xacro)), preservando todos os deslocamentos mecânicos reais: ombro ($`L_{2x} = 12{,}0\text{ mm}`$), cotovelo ($`L_{3x} = 32{,}5\text{ mm}`$) e **punho não-esférico** ($`L_{5x} = 9{,}25\text{ mm}`$).
  * Derivação simbólica automatizada via **SymPy** com exportação para páginas **HTML + LaTeX / MathJax** e interface gráfica interativa (**Tkinter IHM**) para cálculo instantâneo de posição (X, Y, Z) e orientação **Roll-Pitch-Yaw (RPY)**.
* **Cinemática Diferencial Completa 6 × 6 e Controle Direto via ROS (MCD):**
  * Construção simbólica e numérica da matriz Jacobiana completa 6 × 6 ($`{}^0J_\omega`$ de rotação + $`{}^0J_v`$ de translação) com interface gráfica Tkinter e validação do caso cinemático unitário ($`\dot{J}_i = 1\text{ rad/s}`$ em $`J = 0^\circ`$).
  * **Contorno do MoveIt! via `roslibpy`:** envia perfis trapezoidais de velocidade em rad/s (3 modos cinemáticos) diretamente ao controlador de baixo nível `/niryo_robot_follow_joint_trajectory_controller/command`.
  * **Validação Experimental a 50 Hz com Derivação LOESS:** lê os encoders reais em `/joint_states` a 50 Hz, aplica regressão quadrática local sem atraso de fase (**LOESS**) para obter $`\dot{q}(t)`$ e valida a velocidade prevista pela Jacobiana ($`\|\mathbf{v}^J\|`$) contra a medição real do robô ($`\|\mathbf{v}^{\text{Niryo}}\|`$), exportando tabelas CSV e gráficos comparativos.
* **Posicionamento Cartesiano e Trajetórias Contínuas 3D (MGI):**
  * Comando interativo por coordenadas (X, Y, Z) com busca automática de orientação RPY atingível (`Aller_XYZ_Angles_Reels.py`).
  * Execução contínua de **trajetórias circulares e elípticas em qualquer plano 3D** (XY, YZ, XZ ou inclinado) com adaptação automática da pinça e registro dos encoders a 50 Hz em CSV (`Trajectoire_Cercle_XYZ.py`).
* **Metrologia e Repetibilidade Cartesiana (Pior Caso):**
  * Ensaio estatístico de precisão e repetibilidade articular ($`N = 30`$ ciclos bidirecionais) com ajuste Gaussiano (`Test_Precision_Articulations.py`).
  * Propagação de erros no espaço cartesiano para todas as $`2^6 = 64`$ combinações de pior caso (`Etude_Repetabilite_Cartesienne.py`), gerando o círculo de dispersão no plano XY e a nuvem de erro 3D.

---

## 👤 Author / Autor

**Gustavo Gianmarino**
* 🐙 GitHub: [@g-gianmarino](https://github.com/g-gianmarino)
* 📧 Email: [gustavogianm@gmail.com](mailto:gustavogianm@gmail.com)

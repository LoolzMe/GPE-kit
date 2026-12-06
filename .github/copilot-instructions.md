# GPE-kit: Vortex Structures in Ultralight Bosonic Dark Matter

A JAX-accelerated 3D numerical suite for solving the **Gross-Pitaevskii-Poisson (GPP)** and **Ginzburg-Landau (GL)** equations around rotating (Kerr) supermassive black holes.

* **Author:** Vladyslav Tysiachnyi  
* **Advisor:** Dr. Alexander Yakimenko  
* **Affiliation:** Taras Shevchenko National University of Kyiv, Department of Physics of Functional Materials (2026)  
* **Overleaf Project:** [Thesis Manuscript](https://www.overleaf.com/read/gqzmzzdczbyb#5b8d5b)

---

## 1. Physics Overview: The Dimensionless GPP System

We model an Ultralight Bosonic Dark Matter (ULDM) solitonic core surrounding a rotating Kerr black hole with gravitational radius $R_S = G M_{\text{BH}}/c^2$, Kerr spin parameter $a = \tilde{a} R_S$, and boson Compton wavelength $\lambda_c = \hbar / (m_b c)$.

Rescaling spatial coordinates by the characteristic halo length scale $L$ yields the dimensionless **Gross-Pitaevskii-Poisson system**:

$$i \partial_t \psi = \left( -\frac{1}{2}\Delta + |\psi|^2 + \Phi(\mathbf{r}) + i \Omega(r)\partial_\phi \right)\psi, \qquad \Delta \Phi^{\text{DM}} = |\psi|^2$$

where the effective potential and gravitomagnetic Lense-Thirring frame-dragging field are:

$$\Phi(\mathbf{r}) = \Phi^{\text{DM}}(\mathbf{r}) - \frac{G}{r} - \frac{R_N}{r^2}, \qquad \Omega(r) = \frac{\Omega}{r^3}$$

### The 4 Dimensionless Control Parameters
Three dimensionless parameters fix the black hole, and one fixes the dark matter halo:

$$G = \frac{L R_S}{\lambda_c^2}, \qquad R_N = 2\left(\frac{R_S}{\lambda_c}\right)^2, \qquad \Omega_0 = \frac{2 a R_S}{\lambda_c L}, \qquad N_0 = \int |\psi|^2 d^3r = 4\pi \frac{M_{\text{DM}}}{m_{\text{pl}}} \sqrt{\frac{\lambda}{8\pi}}$$

### Analytical Stability & Inner Cutoff Radius
1. **Frobenius Stability Bound:** Near the horizon, the radial equation is dominated by the relativistic $-R_N/r^2$ potential. Real roots require:
   $$R_N \le \frac{1}{8} \implies m_b \le 8 \times 10^{-18}\text{ eV} \quad (\text{for Sgr A}^*)$$
2. **Inner Excision Radius ($R_{\text{cutoff}}$):** The non-relativistic expansion breaks down when frame-dragging gradients vary on scales smaller than the condensate coherence length $\xi_{\text{eff}}$. Equating these scales defines the inner cutoff mask:
   $$\frac{r_{\text{min}}}{R_S} \sim \sqrt{2 \frac{a}{R_S}\frac{\lambda_c}{R_S}} \iff R_{\text{cutoff}} = \sqrt{\frac{\Omega}{\tilde{a}_0 G}}$$

---

## 2. Repository Structure

```text
GPE-kit/
├── gpe_kit/                           # Core JAX Python Package (64-bit precision)
│   ├── physics/parameters.py          # `GPP_ParameterSpace`: Maps (m_b, M_BH, M_DM, N_0) -> (G, RN, Omega)
│   ├── grid/mesh.py                   # `RegularizedGrid3D`: 3D Cartesian & spectral k-space mesh
│   ├── solvers/
│   │   ├── poisson.py                 # `MultigridPoissonSolver`: 3D V-cycle with quadrupole BCs
│   │   └── macro_bh.py                # `HardCoreBHSolver`: Strang-split ITP & unitary RTP solver
│   ├── initial_states/seeding.py      # Gaussian + vortex charge seeding & symmetry-breaking noise
│   ├── diagnostics/
│   │   ├── metrics.py                 # Energy functional, chemical potential (\mu), and PDE residuals
│   │   └── verification.py            # 1D radial (\Omega=0) benchmark & 3D N-convergence harness
│   ├── io/checkpoints.py              # Device-safe .npz state serialization
│   └── vis/
│       ├── slices_2d.py               # Equatorial cross-sections & multi-angle 2D tomography
│       └── isosurface_3d.py           # PyVista 3D isosurface rendering (.png & interactive .html)
│
├── notebooks/                         # Reproducible Jupyter Workflows
│   ├── 01_GPP_BlackHole_3D_Models.ipynb
│   └── 02_N0_Parameter_Sweep_and_Convergence.ipynb
│
├── gl_solver/                         # Ginzburg-Landau dipole analogy & vortex line tracing
│   ├── GL_Jax.ipynb
│   └── GL_Jax_Analysis.ipynb
└── archive/                           # Deprecated / experimental scripts (simulated annealing, subgrid)
```

---

## 3. Quickstart & Installation (via `uv`)

### 1. Install Environment
```bash
# Install uv if not already present
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install with NVIDIA CUDA 12 GPU support
uv python pin 3.12
uv sync --extra gpu
uv pip install -e .
```
*(For CPU-only machines, run `uv sync` without `--extra gpu`).*

### 2. Exploring Parameter Space ($N_0$) & Generating 3D Models
Open **`notebooks/01_GPP_BlackHole_3D_Models.ipynb`** in VS Code or JupyterLab (`uv run jupyter lab`) and edit the top parameter cell:

```python
N_0        = 100.0     # Change N_0 to traverse the ULDM mass/self-interaction space
M_DM_Msun  = 1e6       # Halo core mass (M_sun)
m_b_eV     = 8e-18     # Boson mass (eV)
M_BH_Msun  = 4.15e6    # Black hole mass (M_sun)
spin_boost = 700.0     # 200.0 = Below vortex threshold (sphere) | 700.0 = Above threshold (vortex loops)
```
Click **Run All** to compute the dimensionless parameters, evolve the 3D wavefunction via Imaginary-Time Propagation (ITP) or Real-Time Propagation (RTP), verify the PDE residual $|(H-\mu)\psi|$, and export the 3D PyVista isosurface model.
import numpy as np
from astropy import units as u
from astropy import constants as const

class GPP_ParameterSpace:
    """
    Translates physical observables into dimensionless Gross-Pitaevskii-Poisson (GPP) 
    parameters for a spectral or finite-difference PDE solver, anchored by the DM halo mass.
    """
    def __init__(self, m_b_eV: float, M_BH_Msun: float, a_tilde: float = 1.0):
        # Physical Constants
        self.m_b = (m_b_eV * u.eV / const.c**2).to(u.kg)
        self.M_BH = (M_BH_Msun * u.M_sun).to(u.kg)
        self.a_tilde = a_tilde
        
        self.m_pl = np.sqrt(const.hbar * const.c / const.G).to(u.kg)
        
        # Characteristic Scales
        self.R_S = (const.G * self.M_BH / const.c**2).to(u.pc)
        self.lambda_c = (const.hbar / (self.m_b * const.c)).to(u.pc)
        self.a_phys = self.a_tilde * self.R_S
        
        print(f"System Initialized:")
        print(f" -> Boson Mass (m_b): {self.m_b.value:.4e} kg")
        print(f" -> Gravitational Radius (R_S): {self.R_S.value:.4e} pc")
        print(f" -> Compton Wavelength (lambda_c): {self.lambda_c.value:.4e} pc")
        print(f" -> Physical Kerr Spin (a): {self.a_phys.value:.4e} pc\n")

    def get_dimensionless_params(
        self,
        M_DM_Msun: float,
        N_0: float = 100.0,
        spin_boost: float = 1.0,
        n_local: float = 3.0,
    ):
        """
        Computes GPP parameters implicitly dynamically calculating L from the macroscopic M_DM.
        """
        M_DM = (M_DM_Msun * u.M_sun).to(u.kg)
        
        # 1. Back-calculate Simulation Length L from fixed N_0 and macroscopic Mass
        # 4*pi*G*M_DM = N_0 * c^2 * lambda_c^2 / L  =>  L = N_0 * c^2 * lambda_c^2 / (4*pi*G*M_DM)
        L_phys = (N_0 * const.c**2 * self.lambda_c**2) / (4.0 * np.pi * const.G * M_DM)
        L = L_phys.to(u.pc)
        L_pc = L.value
        
        # 2. Coordinate Expansion Parameters
        epsilon = (self.R_S / L).to(u.dimensionless_unscaled).value
        lambdac = (self.lambda_c / L).to(u.dimensionless_unscaled).value 
        mass_ratio = (self.m_pl / self.m_b).to(u.dimensionless_unscaled).value
        
        # 3. PDE Coupling Parameters
        R_N = 2.0 * (epsilon / lambdac)**2
        Omega_0 = 2.0 * self.a_tilde * epsilon**2 / lambdac
        Omega = spin_boost * Omega_0
        G_dim = epsilon / lambdac**2 
        
        # 4. Gross-Pitaevskii Non-linear Scaling (g_dim)
        g_dim = (1.0 / (64.0 * np.pi**2)) * (lambdac**4) * (mass_ratio**4)
        
        # 5. Physical Nonlinear Coupling g & Boundary Collapse
        # g = 4 * pi * G * m_b^2 * L^2
        g_phys = 4.0 * np.pi * const.G * self.m_b**2 * L**2
        
        # Boundary collapse mapping: M_BH / (m_b * L^2)
        boundary_grouping = self.M_BH / (self.m_b * L**2)
        
        # 6. Dynamical Boundary Conditions
        r_min_phys = (const.c**2 * self.a_tilde * self.R_S * N_0 * L) / (8.0 * np.pi * const.G * self.m_b * n_local)
        r_min_5_phys = self.R_S * np.sqrt(2 * const.c * self.a_tilde) * ((N_0 * L) / (4.0 * np.pi * const.G * self.m_b * n_local))**(1/4)
        r_min_1_phys = self.R_S * np.sqrt(2 * self.a_tilde * lambdac / epsilon)
        
        return {
            "M_DM_Msun": M_DM_Msun,
            "RN": R_N,
            "R_N": R_N,
            "Omega": Omega,
            "Omega_0": Omega_0,
            "G": G_dim,
            "N_0": N_0,
            "spin_boost": spin_boost,
            "a_tilde": self.a_tilde,
            "L_pc": L_pc,
            "epsilon": epsilon,
            "g_dim": g_dim,
            "g_phys": g_phys,
            "boundary_grouping": boundary_grouping,
            "r_min_1_dim": (r_min_1_phys.to(u.pc) / L).to(u.dimensionless_unscaled).value,
            "r_min_4_dim": (r_min_phys.to(u.pc) / L).to(u.dimensionless_unscaled).value,
            "r_min_5_dim": (r_min_5_phys.to(u.pc) / L).to(u.dimensionless_unscaled).value,
        }

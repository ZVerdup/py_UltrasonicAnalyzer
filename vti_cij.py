"""
vti_cij.py — VTI Stiffness Tensor and Dynamic Moduli
=====================================================
Standalone module for computing elastic stiffness coefficients (Cij),
dynamic engineering moduli, Thomsen parameters, and QC flags from
ultrasonic velocity measurements in a transversely isotropic (VTI) medium.

Usage:
    from vti_cij import compute_cij, compute_moduli, compute_thomsen, run_qc_checks

    cij = compute_cij(Vp_H=16500, Vs_H=9200, Vp_V=14200, Vs_V=8400,
                       Vp_45=15800, rho=2.60)
    moduli = compute_moduli(cij)
    thomsen = compute_thomsen(cij)
    qc = run_qc_checks(cij, moduli)

Units:
    Velocities in ft/s, density in g/cc, stiffness and moduli in psi.
"""

import numpy as np

# Conversion factor: rho(g/cc) * V^2(ft/s) -> psi
# Derivation: (rho*1000 [kg/m3]) * (V*0.3048 [m/s])^2 / 6894.757 [Pa/psi]
K_FACTOR = 0.013474

# Default density for shales when log density is unavailable
DEFAULT_DENSITY = 2.55  # g/cc


def compute_cij(Vp_H, Vs_H, Vp_V, Vs_V, Vp_45, rho,
                Vs_45=None, c13_mode='christoffel'):
    """Compute the 5 independent VTI stiffness coefficients from velocities.

    Parameters
    ----------
    Vp_H : float — P-wave velocity, horizontal (ft/s)
    Vs_H : float — S-wave velocity, horizontal (ft/s)
    Vp_V : float — P-wave velocity, vertical (ft/s)
    Vs_V : float — S-wave velocity, vertical (ft/s)
    Vp_45 : float — P-wave velocity at 45 degrees (ft/s)
    rho : float — bulk density (g/cc)
    Vs_45 : float or None — S-wave velocity at 45 degrees (ft/s)
        Required when c13_mode='ps_combined'
    c13_mode : str
        'christoffel' — standard Christoffel quasi-P eigenvalue (uses Vp_45 only)
        'ps_combined' — uses both Vp_45 and Vs_45 (Eq. 12 in Sassen & Abell 2021):
            C13 = sqrt( (4*rho^2*(Vp45^2 - Vs45^2)^2 - (C11-C33)^2) / 4 ) - C44

    Returns
    -------
    dict with keys:
        C11, C12, C13, C33, C44, C66 : float (psi)
        c13_method : str ('direct', 'ps_combined', or 'elliptic')
    """
    C33 = rho * Vp_V**2 * K_FACTOR
    C44 = rho * Vs_V**2 * K_FACTOR
    C11 = rho * Vp_H**2 * K_FACTOR
    C66 = rho * Vs_H**2 * K_FACTOR
    C12 = C11 - 2.0 * C66

    if c13_mode == 'ps_combined' and Vs_45 is not None and Vs_45 > 0:
        # Eq. 12 (Sassen & Abell 2021): uses both Vp_45 and Vs_45
        # C13 = [ (4*rho^2*(Vp45^2 - Vs45^2)^2 - (C11-C33)^2) / 4 ]^0.5 - C44
        M_diff = rho * (Vp_45**2 - Vs_45**2) * K_FACTOR  # psi
        discriminant = 4.0 * M_diff**2 - (C11 - C33)**2
        if discriminant > 0:
            C13 = np.sqrt(discriminant / 4.0) - C44
            c13_method = 'ps_combined'
        else:
            # Fallback to elliptic if discriminant is negative
            arg = (C33 - C44) * (C11 - C44)
            C13 = np.sqrt(max(arg, 0)) - C44
            c13_method = 'elliptic'
    else:
        # Standard Christoffel quasi-P eigenvalue at theta=45 (uses Vp_45 only)
        M45 = rho * Vp_45**2 * K_FACTOR
        X = 2.0 * M45 - (C11 + C33) / 2.0 - C44
        half_diff_sq = ((C11 - C33) / 2.0) ** 2
        c13_method = 'direct'

        if X > 0 and X**2 > half_diff_sq:
            C13 = -C44 + np.sqrt(X**2 - half_diff_sq)
        else:
            arg = (C33 - C44) * (C11 - C44)
            C13 = np.sqrt(max(arg, 0)) - C44
            c13_method = 'elliptic'

    return {
        'C11': C11, 'C12': C12, 'C13': C13,
        'C33': C33, 'C44': C44, 'C66': C66,
        'c13_method': c13_method,
    }


def build_stiffness_matrix(cij):
    """Build the 6x6 VTI stiffness matrix (Voigt notation) from Cij dict.

    Parameters
    ----------
    cij : dict — output of compute_cij()

    Returns
    -------
    C : np.ndarray (6, 6) — stiffness matrix in psi
    """
    C = np.zeros((6, 6))
    C[0, 0] = C[1, 1] = cij['C11']
    C[2, 2] = cij['C33']
    C[0, 1] = C[1, 0] = cij['C12']
    C[0, 2] = C[2, 0] = cij['C13']
    C[1, 2] = C[2, 1] = cij['C13']
    C[3, 3] = C[4, 4] = cij['C44']
    C[5, 5] = cij['C66']
    return C


def compute_moduli(cij):
    """Compute dynamic engineering moduli via compliance matrix inversion.

    Parameters
    ----------
    cij : dict — output of compute_cij()

    Returns
    -------
    dict with keys:
        E_V : float — vertical Young's modulus (psi)
        E_H : float — horizontal Young's modulus (psi)
        nu_V : float — Poisson's ratio (load vertical, strain horizontal)
        nu_H : float — Poisson's ratio (load horizontal, strain vertical)
        nu_HH : float — in-plane horizontal Poisson's ratio
        S : np.ndarray (6, 6) — compliance matrix (psi^-1)
    """
    C = build_stiffness_matrix(cij)
    try:
        S = np.linalg.inv(C)
    except np.linalg.LinAlgError:
        return {
            'E_V': np.nan, 'E_H': np.nan,
            'nu_V': np.nan, 'nu_H': np.nan, 'nu_HH': np.nan,
            'S': np.full((6, 6), np.nan),
        }

    E_V = 1.0 / S[2, 2] if S[2, 2] != 0 else np.nan
    E_H = 1.0 / S[0, 0] if S[0, 0] != 0 else np.nan
    nu_V = -S[0, 2] / S[2, 2] if S[2, 2] != 0 else np.nan
    nu_H = -S[0, 2] / S[0, 0] if S[0, 0] != 0 else np.nan
    nu_HH = -S[0, 1] / S[0, 0] if S[0, 0] != 0 else np.nan

    return {
        'E_V': E_V, 'E_H': E_H,
        'nu_V': nu_V, 'nu_H': nu_H, 'nu_HH': nu_HH,
        'S': S,
    }


def compute_thomsen(cij):
    """Compute Thomsen anisotropy parameters.

    Parameters
    ----------
    cij : dict — output of compute_cij()

    Returns
    -------
    dict with keys:
        epsilon : float — P-wave anisotropy (C11-C33)/(2*C33)
        gamma : float — S-wave anisotropy (C66-C44)/(2*C44)
        delta : float — near-vertical P-wave anisotropy
    """
    C11, C33, C44, C66, C13 = (
        cij['C11'], cij['C33'], cij['C44'], cij['C66'], cij['C13'])

    eps = (C11 - C33) / (2.0 * C33) if C33 != 0 else np.nan
    gam = (C66 - C44) / (2.0 * C44) if C44 != 0 else np.nan

    denom = 2.0 * C33 * (C33 - C44)
    if denom != 0:
        delta = ((C13 + C44)**2 - (C33 - C44)**2) / denom
    else:
        delta = np.nan

    return {'epsilon': eps, 'gamma': gam, 'delta': delta}


def check_ti_stability(cij):
    """Check VTI stability conditions.

    Parameters
    ----------
    cij : dict — output of compute_cij()

    Returns
    -------
    tuple (all_pass: bool, details: list of (name, passed) tuples)
    """
    C11, C12, C13, C33, C44, C66 = (
        cij['C11'], cij['C12'], cij['C13'],
        cij['C33'], cij['C44'], cij['C66'])
    checks = [
        ('C11 > 0', C11 > 0),
        ('C33 > 0', C33 > 0),
        ('C44 > 0', C44 > 0),
        ('C66 > 0', C66 > 0),
        ('C11 > |C12|', C11 > abs(C12)),
        ('C11*C33 > C13^2', C11 * C33 > C13**2),
        ('(C11+C12)*C33 > 2*C13^2', (C11 + C12) * C33 > 2.0 * C13**2),
    ]
    all_pass = all(p for _, p in checks)
    return all_pass, checks


def run_qc_checks(cij, moduli):
    """Run the 6 QC flag checks for a single depth point.

    Parameters
    ----------
    cij : dict — output of compute_cij()
    moduli : dict — output of compute_moduli()

    Returns
    -------
    list of dicts, each with:
        label : str — short flag label
        passed : bool — True = green, False = red
        detail : str — description of what was checked
    """
    # Flag 1: TI Stability
    ti_pass, _ = check_ti_stability(cij)

    # Flag 2: nu_V valid
    nu_v = moduli.get('nu_V', np.nan)
    nu_v_pass = (0.1 < nu_v < 0.4) if np.isfinite(nu_v) else False

    # Flag 3: nu_H valid
    nu_h = moduli.get('nu_H', np.nan)
    nu_h_pass = (0.1 < nu_h < 0.4) if np.isfinite(nu_h) else False

    # Flag 4: nu_HH valid
    nu_hh = moduli.get('nu_HH', np.nan)
    nu_hh_pass = (0.1 < nu_hh < 0.4) if np.isfinite(nu_hh) else False

    # Flag 5: E valid
    e_v = moduli.get('E_V', np.nan)
    e_h = moduli.get('E_H', np.nan)
    e_pass = (np.isfinite(e_v) and e_v > 0 and
              np.isfinite(e_h) and e_h > 0)

    # Flag 6: C13 direct (not elliptic fallback)
    c13_method = cij.get('c13_method', 'elliptic')
    c13_pass = c13_method in ('direct', 'ps_combined')

    return [
        {'label': 'TI Stable',    'passed': ti_pass,
         'detail': 'All VTI stability conditions'},
        {'label': '\u03bd_V',      'passed': nu_v_pass,
         'detail': f'\u03bd_V = {nu_v:.3f}' if np.isfinite(nu_v) else 'N/A'},
        {'label': '\u03bd_H',      'passed': nu_h_pass,
         'detail': f'\u03bd_H = {nu_h:.3f}' if np.isfinite(nu_h) else 'N/A'},
        {'label': '\u03bd_HH',     'passed': nu_hh_pass,
         'detail': f'\u03bd_HH = {nu_hh:.3f}' if np.isfinite(nu_hh) else 'N/A'},
        {'label': 'E Valid',       'passed': e_pass,
         'detail': f'E_V={e_v:.0f}, E_H={e_h:.0f}' if (
             np.isfinite(e_v) and np.isfinite(e_h)) else 'N/A'},
        {'label': 'C13 Direct',    'passed': c13_pass,
         'detail': cij.get('c13_method', 'unknown')},
    ]


def compute_all_at_depth(Vp_H, Vs_H, Vp_V, Vs_V, Vp_45, rho,
                         Vs_45=None, c13_mode='christoffel'):
    """Convenience function: compute everything for a single depth.

    Parameters
    ----------
    Vp_H, Vs_H, Vp_V, Vs_V, Vp_45 : float — velocities in ft/s
    rho : float — density in g/cc
    Vs_45 : float or None — S-wave velocity at 45 deg (ft/s), for ps_combined mode
    c13_mode : str — 'christoffel' or 'ps_combined'

    Returns
    -------
    dict with keys:
        cij : dict — stiffness coefficients
        moduli : dict — engineering moduli
        thomsen : dict — Thomsen parameters
        qc : list — QC flag results
    Returns None if any required velocity is invalid (<= 0).
    """
    for v in [Vp_H, Vs_H, Vp_V, Vs_V, Vp_45]:
        if v is None or not np.isfinite(v) or v <= 0:
            return None

    if c13_mode == 'ps_combined':
        if Vs_45 is None or not np.isfinite(Vs_45) or Vs_45 <= 0:
            return None

    if rho is None or not np.isfinite(rho) or rho <= 0:
        rho = DEFAULT_DENSITY

    cij = compute_cij(Vp_H, Vs_H, Vp_V, Vs_V, Vp_45, rho,
                       Vs_45=Vs_45, c13_mode=c13_mode)
    moduli = compute_moduli(cij)
    thomsen = compute_thomsen(cij)
    qc = run_qc_checks(cij, moduli)

    return {
        'cij': cij,
        'moduli': moduli,
        'thomsen': thomsen,
        'qc': qc,
    }
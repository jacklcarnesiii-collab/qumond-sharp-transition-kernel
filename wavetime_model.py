import numpy as np
c = 2.99792458e8
G = 6.67430e-11
AU_to_m = 1.495978707e11
kpc_to_m = 3.08567758e19
km_to_m = 1000.0
Msun = 1.98847e30
a0 = 1.15e-10
def nu_p(y, p=1.0):
    """Phenomenological 1-parameter QUMOND sharp-transition kernel: nu_p(y) = (1 - exp(-y^(2p)))^(-1/(4p))."""
    y_safe = np.maximum(y, 1e-12)
    arg = np.clip(y_safe**(2.0 * p), 1e-15, 500.0)
    return (1.0 - np.exp(-arg))**(-1.0 / (4.0 * p))
def nu_wavetime(x_N):
    """Primary p=1.00 exponential QUMOND kernel: nu(x_N) = (1 - exp(-x_N))^(-1/4), x_N = (g_N / a0)^2."""
    x_safe = np.clip(x_N, 1e-15, 500.0)
    return (1.0 - np.exp(-x_safe))**(-0.25)
def elliptic_dimensionless_ratio(x_N):
    """Dimensionless QUMOND ellipticity ratio mu_r / mu_t = 1 / (1 + 2 x d(ln nu)/dx) > 0."""
    x_safe = np.clip(x_N, 1e-15, 500.0)
    ex = np.exp(-x_safe)
    return 1.0 / (1.0 - 0.5 * x_safe * ex / (1.0 - ex))

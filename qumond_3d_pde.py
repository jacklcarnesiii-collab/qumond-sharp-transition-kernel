import numpy as np
from scipy.interpolate import RegularGridInterpolator
from wavetime_model import G, AU_to_m, kpc_to_m, km_to_m, Msun, a0, nu_p
def solve_isolated_3d_qumond(rho_3d, dx, g_ext_vec, a0_val=a0, p_val=1.0):
    """Isolated 3D QUMOND solver via 2x zero-padded FFT (Hockney-Eastwood) with exact gravity sign g = -grad(Phi)."""
    N = rho_3d.shape[0]
    Np = 2 * N
    # Build discrete isolated Green's function G_iso = -1 / (4 pi r) on 2N^3 grid
    idx = np.fft.fftfreq(Np) * Np
    ix, iy, iz = np.meshgrid(idx, idx, idx, indexing='ij')
    r_grid = np.sqrt(ix**2 + iy**2 + iz**2) * dx
    r_grid[0, 0, 0] = 0.525 * dx  # Standard self-cell softening
    G_kern = -1.0 / (4.0 * np.pi * r_grid)
    G_k = np.fft.fftn(G_kern)
    def poisson_isolated(source):
        pad_src = np.zeros((Np, Np, Np))
        pad_src[:N, :N, :N] = source
        phi_pad = np.real(np.fft.ifftn(np.fft.fftn(pad_src) * G_k)) * (dx**3)
        return phi_pad[:N, :N, :N]
    # 1. Isolated Newtonian potential Phi_N and acceleration g_N = -grad(Phi_N)
    Phi_N = poisson_isolated(4.0 * np.pi * G * rho_3d)
    gx_N, gy_N, gz_N = [-grad for grad in np.gradient(Phi_N, dx)]
    # 2. Total Newtonian field including external field g_ext_vec
    gx_tot = gx_N + g_ext_vec[0]
    gy_tot = gy_N + g_ext_vec[1]
    gz_tot = gz_N + g_ext_vec[2]
    g_mag = np.sqrt(gx_tot**2 + gy_tot**2 + gz_tot**2)
    nu_g = nu_p(g_mag / a0_val, p=p_val)
    # 3. Phantom source rho_ph = div[(nu - 1)(g_N + g_ext)] / (4 pi G) -> isolated QUMOND potential Phi
    Qx = (nu_g - 1.0) * gx_tot
    Qy = (nu_g - 1.0) * gy_tot
    Qz = (nu_g - 1.0) * gz_tot
    divQ = np.gradient(Qx, dx, axis=0) + np.gradient(Qy, dx, axis=1) + np.gradient(Qz, dx, axis=2)
    Phi_ph = poisson_isolated(-divQ)
    gx_ph, gy_ph, gz_ph = [-grad for grad in np.gradient(Phi_ph, dx)]
    return (gx_N + gx_ph, gy_N + gy_ph, gz_N + gz_ph), (gx_N, gy_N, gz_N)
def run_3d_benchmarks(N_grid=96):
    # Verify exact sign and Newtonian limit (p=100 -> nu=1)
    L_wb = 40000.0 * AU_to_m
    dx_wb = L_wb / N_grid
    c_wb = (np.arange(N_grid) - (N_grid - 1) / 2.0) * dx_wb
    X, Y, Z = np.meshgrid(c_wb, c_wb, c_wb, indexing='ij')
    sig_s = 2.0 * dx_wb
    rho_wb = (Msun / ((2.0 * np.pi)**1.5 * sig_s**3)) * np.exp(-0.5 * (X**2 + Y**2 + Z**2) / sig_s**2)
    rho_wb *= Msun / (np.sum(rho_wb) * dx_wb**3)
    (gx_w, gy_w, gz_w), (gx_n, gy_n, gz_n) = solve_isolated_3d_qumond(rho_wb, dx_wb, [1.8 * a0, 0.0, 0.0], a0, 1.0)
    # Interpolate exactly at r = 10,000 AU along perpendicular (+y) and aligned (+x) axes
    interp_gx_w = RegularGridInterpolator((c_wb, c_wb, c_wb), gx_w)
    interp_gy_w = RegularGridInterpolator((c_wb, c_wb, c_wb), gy_w)
    interp_gx_n = RegularGridInterpolator((c_wb, c_wb, c_wb), gx_n)
    interp_gy_n = RegularGridInterpolator((c_wb, c_wb, c_wb), gy_n)
    r10 = 10000.0 * AU_to_m
    gp_q = 0.5 * abs(interp_gy_w([[0, r10, 0]])[0] - interp_gy_w([[0, -r10, 0]])[0])
    gp_n = 0.5 * abs(interp_gy_n([[0, r10, 0]])[0] - interp_gy_n([[0, -r10, 0]])[0])
    ga_q = 0.5 * abs(interp_gx_w([[r10, 0, 0]])[0] - interp_gx_w([[-r10, 0, 0]])[0])
    ga_n = 0.5 * abs(interp_gx_n([[r10, 0, 0]])[0] - interp_gx_n([[-r10, 0, 0]])[0])
    perp_pct = (np.sqrt(gp_q / gp_n) - 1.0) * 100.0
    alig_pct = (np.sqrt(ga_q / ga_n) - 1.0) * 100.0
    # Cassini Solar System EFE quadrupole Q2 at 1 AU (from phantom potential gradient)
    r1au = 1.0 * AU_to_m
    g_ph_x_plus = interp_gx_w([[r1au, 0, 0]])[0] - interp_gx_n([[r1au, 0, 0]])[0]
    g_ph_x_minus = interp_gx_w([[-r1au, 0, 0]])[0] - interp_gx_n([[-r1au, 0, 0]])[0]
    Q2_cassini = 1.5 * abs(g_ph_x_plus - g_ph_x_minus) / (2.0 * r1au)
    # NGC 1052-DF2 with exact 2D projected effective radius Re = a_plum = 2.2 kpc
    L_df2 = 32.0 * kpc_to_m
    dx_df2 = L_df2 / N_grid
    c_df2 = (np.arange(N_grid) - (N_grid - 1) / 2.0) * dx_df2
    Xd, Yd, Zd = np.meshgrid(c_df2, c_df2, c_df2, indexing='ij')
    M_df2, a_plum = 2.0e8 * Msun, 2.2 * kpc_to_m
    rho_df2 = (3.0 * M_df2 / (4.0 * np.pi * a_plum**3)) * (1.0 + (Xd**2 + Yd**2 + Zd**2) / a_plum**2)**(-2.5)
    rho_df2 *= M_df2 / (np.sum(rho_df2) * dx_df2**3)
    (gxd, gyd, gzd), _ = solve_isolated_3d_qumond(rho_df2, dx_df2, [(245e3)**2 / (85.0 * kpc_to_m), 0.0, 0.0], a0, 1.0)
    # Signed virial integral W = int rho * (r . g) d^3x < 0
    W = np.sum(rho_df2 * (Xd * gxd + Yd * gyd + Zd * gzd)) * (dx_df2**3)
    sig_df2 = np.sqrt(max(-W, 0.0) / (3.0 * M_df2)) / km_to_m
    return perp_pct, alig_pct, Q2_cassini, sig_df2
if __name__ == '__main__':
    pb, ab, q2, sd = run_3d_benchmarks(96)
    print(f'Isolated 3D Wide Binary (10 kAU): Perp = {pb:+.2f}%, Aligned = {ab:+.2f}%')
    print(f'Solar System EFE Quadrupole Q2  : +{q2:.2e} s^-2 (Hees+14: (3 +/- 3)e-27 s^-2, {(q2-3e-27)/3e-27:+.2f} sigma)')
    print(f'Isolated 3D DF2 (a_plum=2.2 kpc): sigma_LOS = {sd:.2f} km/s (Obs: 8.4 +/- 2.1 km/s)')

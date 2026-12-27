import os
import numpy as np
import matplotlib.pyplot as plt
from wavetime_model import kpc_to_m, km_to_m, Msun, a0
from qumond_3d_pde import solve_isolated_3d_qumond
os.makedirs('outputs', exist_ok=True)
def run_dsph_catalog(N=96):
    dwarfs = [
        ('Fornax',      2.0e7 * Msun, 0.71, 149.0, 220.0, 11.7, 0.9),
        ('Sculptor',    2.3e6 * Msun, 0.28,  86.0, 220.0,  9.2, 1.4),
        ('Leo I',       5.5e6 * Msun, 0.25, 258.0, 220.0,  9.2, 1.4),
        ('Draco',       2.9e5 * Msun, 0.22,  76.0, 220.0,  9.1, 1.2),
        ('Carina',      3.8e5 * Msun, 0.25, 107.0, 220.0,  6.6, 1.2),
        ('Sextans',     4.4e5 * Msun, 0.69,  89.0, 220.0,  7.9, 1.3),
        ('Crater II',   1.6e5 * Msun, 1.07, 117.0, 220.0,  2.7, 0.3),
        ('Antlia II',   8.8e5 * Msun, 2.92, 132.0, 220.0,  5.7, 1.1),
        ('NGC1052-DF2', 2.0e8 * Msun, 2.20,  85.0, 245.0,  8.4, 2.1),
        ('NGC1052-DF4', 1.5e8 * Msun, 1.60,  80.0, 245.0,  4.2, 2.2),
    ]
    names, sig_q, sig_o, err_o, rows = [], [], [], [], []
    for name, m_s, re_k, d_h, v_h, s_obs, e_obs in dwarfs:
        a_plum = re_k * kpc_to_m
        L_box = 14.0 * a_plum
        dx = L_box / N
        c_1d = (np.arange(N) - (N - 1) / 2.0) * dx
        X, Y, Z = np.meshgrid(c_1d, c_1d, c_1d, indexing='ij')
        rho = (3.0 * m_s / (4.0 * np.pi * a_plum**3)) * (1.0 + (X**2 + Y**2 + Z**2) / a_plum**2)**(-2.5)
        rho *= m_s / (np.sum(rho) * dx**3)
        g_ext = ((v_h * km_to_m)**2) / (d_h * kpc_to_m)
        (gx, gy, gz), _ = solve_isolated_3d_qumond(rho, dx, [g_ext, 0.0, 0.0], a0, 1.0)
        W = np.sum(rho * (X * gx + Y * gy + Z * gz)) * (dx**3)
        sq = np.sqrt(max(-W, 0.0) / (3.0 * m_s)) / km_to_m
        names.append(name); sig_q.append(sq); sig_o.append(s_obs); err_o.append(e_obs)
        rows.append(f'{name:<13} | g_ext={g_ext/a0:.3f} a0 | 3D QUMOND={sq:5.2f} km/s | Obs={s_obs:4.1f}+/-{e_obs:3.1f} | {(sq-s_obs)/e_obs:+5.2f} sigma')
    with open('outputs/blind_dsph_3d_qumond.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(rows) + '\n')
    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    ax.plot([0, 15], [0, 15], 'k--', lw=1.4, label='1:1 Equilibrium Prediction')
    ax.errorbar(sig_o, sig_q, xerr=err_o, fmt='o', color='#D94E4E', markersize=6.5, capsize=3, label='Isolated 3D QUMOND (p=1.00, M/L=1.0)')
    for i, txt in enumerate(names):
        ax.annotate(txt, (sig_o[i] + 0.25, sig_q[i] + 0.18), fontsize=8)
    ax.set_xlim(0, 14.5); ax.set_ylim(0, 14.5)
    ax.set_xlabel('Observed Velocity Dispersion sigma_obs (km/s)')
    ax.set_ylabel('Static 3D QUMOND Prediction sigma_pred (km/s)')
    ax.set_title('Out-of-Sample 3D QUMOND Test: Local Group dSphs & UDGs')
    ax.grid(True, alpha=0.25); ax.legend(loc='upper left', fontsize=8.5)
    plt.tight_layout()
    plt.savefig('outputs/blind_dsph_3d_qumond.png', dpi=220)
    print('\n'.join(rows))
if __name__ == '__main__':
    run_dsph_catalog(96)

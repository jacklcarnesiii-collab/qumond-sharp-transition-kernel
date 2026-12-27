import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from wavetime_model import kpc_to_m, km_to_m, a0, nu_wavetime
os.makedirs('outputs', exist_ok=True)
targets = ['NGC2403', 'NGC3198', 'NGC6503', 'DDO154', 'UGC02885', 'NGC2841']
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
axes = axes.flatten()
for idx, name in enumerate(targets):
    fp = os.path.join('data', 'sparc', f'{name}_rotmod.dat')
    if not os.path.exists(fp): continue
    d = np.loadtxt(fp, comments='#')
    r_kpc, r_m, v_obs, err_v = d[:, 0], d[:, 0]*kpc_to_m, d[:, 1], np.maximum(d[:, 2], 0.1)
    v_gas_sq, v_disk_sq, v_bul_sq = np.sign(d[:, 3])*d[:, 3]**2, d[:, 4]**2, d[:, 5]**2
    def loss(ml):
        vb = v_gas_sq + ml[0]*v_disk_sq + 1.4*ml[0]*v_bul_sq
        gn = np.maximum(vb*km_to_m**2, 1.0)/r_m
        vm = np.sqrt(nu_wavetime((gn/a0)**2)*gn*r_m)/km_to_m
        return np.sum(((v_obs - vm)/err_v)**2) + ((ml[0]-0.5)/0.15)**2
    ml_fit = minimize(loss, [0.5], bounds=[(0.2, 1.0)], method='L-BFGS-B').x[0]
    vb_sq = v_gas_sq + ml_fit*v_disk_sq + 1.4*ml_fit*v_bul_sq
    g_N = np.maximum(vb_sq*km_to_m**2, 1.0)/r_m
    v_mod = np.sqrt(nu_wavetime((g_N/a0)**2)*g_N*r_m)/km_to_m
    c2_nu = np.mean(((v_obs - v_mod)/err_v)**2)
    ax = axes[idx]
    ax.errorbar(r_kpc, v_obs, yerr=err_v, fmt='ko', markersize=4, capsize=2, label='SPARC Observed')
    ax.plot(r_kpc, np.sqrt(np.maximum(vb_sq, 0.0)), ':', color='gray', lw=1.6, label=f'Baryons (M/L={ml_fit:.2f})')
    ax.plot(r_kpc, v_mod, '-', color='#D94E4E', lw=2.3, label=f'QUMOND BE (chi2_nu={c2_nu:.2f})')
    ax.set_title(name, fontweight='bold')
    ax.set_xlabel('Radius r (kpc)')
    ax.set_ylabel('V_rot (km/s)')
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join('outputs', 'sparc_qumond_showcase.png'), dpi=220)
print('Step 1 complete!')

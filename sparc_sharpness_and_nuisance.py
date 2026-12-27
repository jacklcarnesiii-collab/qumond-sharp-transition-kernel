import os, glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from wavetime_model import G, AU_to_m, kpc_to_m, km_to_m, Msun
from qumond_3d_pde import nu_p
os.makedirs('outputs', exist_ok=True)
files = sorted(glob.glob(os.path.join('data', 'sparc', '*_rotmod.dat')))
sparc = []
for fp in files:
    d = np.loadtxt(fp, comments='#')
    if len(d) >= 5:
        # Use RAW SPARC velocity errors (no artificial 2.0 km/s floor!)
        err_raw = np.maximum(d[:, 2], 0.1)
        sparc.append((os.path.basename(fp).replace('_rotmod.dat',''), d[:, 0]*kpc_to_m, d[:, 1], err_raw, np.sign(d[:, 3])*d[:, 3]**2, d[:, 4]**2, d[:, 5]**2))
g_N_10 = G * Msun / (10000.0 * AU_to_m)**2
def sparc_data_chi2(pv, a0v):
    tot = 0.0
    for _, rm, vo, ev, vg, vd, vb in sparc:
        gn = np.maximum((vg + 0.5*vd + 0.7*vb) * km_to_m**2, 1.0) / rm
        vm = np.sqrt(nu_p(gn / a0v, pv) * gn * rm) / km_to_m
        tot += np.sum(((vo - vm) / ev)**2)
    return tot
p_grid = np.linspace(0.25, 1.25, 30)
c2_grid = np.array([sparc_data_chi2(pv, 1.15e-10) for pv in p_grid])
dc2_grid = c2_grid - np.min(c2_grid)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
ax1.plot(p_grid, dc2_grid, '-', color='#2B5C8F', lw=2.4)
ax1.axvline(1.0, color='#D94E4E', ls='--', lw=1.8, label='Sharp Exponential Kernel (p = 1.00)')
ax1.axvline(0.25, color='#2E8B57', ls=':', lw=1.8, label='McGaugh RAR Limit (p = 0.25)')
ax1.set_xlabel('Transition Sharpness Parameter p')
ax1.set_ylabel('Raw SPARC Delta Chi^2_data (a_0 = 1.15e-10)')
ax1.set_title('SPARC Transition Sharpness Trade-Off (Raw Errors)')
ax1.grid(True, alpha=0.25); ax1.legend()
s_arr = np.linspace(2.0, 25.0, 50)
g_arr = G * Msun / (s_arr * 1000.0 * AU_to_m)**2
b_p1 = (np.sqrt(nu_p(np.sqrt(g_arr**2 + (1.8*1.15e-10)**2)/1.15e-10, 1.0)) - 1.0)*100.0
b_p25 = (np.sqrt(nu_p(np.sqrt(g_arr**2 + (1.8*1.15e-10)**2)/1.15e-10, 0.25)) - 1.0)*100.0
ax2.plot(s_arr, b_p1, '--', color='#D94E4E', lw=2.2, label='Sharp Kernel (p = 1.00)')
ax2.plot(s_arr, b_p25, '-', color='#2E8B57', lw=2.2, label='McGaugh RAR (p = 0.25)')
ax2.axhspan(0.0, 3.0, color='gray', alpha=0.14, label='Gaia DR3 10 kAU Allowed Band')
ax2.set_xlabel('Binary Separation s (kAU)')
ax2.set_ylabel('1D Algebraic Velocity Boost (%)')
ax2.set_title('Wide-Binary Boost vs. Transition Sharpness')
ax2.grid(True, alpha=0.25); ax2.legend()
plt.tight_layout()
plt.savefig('outputs/qumond_sharpness_p_and_3d_efe.png', dpi=220)
def eval_nuisance_raw(pv, a0v):
    c2_data_nu, tot_data, tot_obj, bic = [], 0.0, 0.0, 0.0
    for _, rm, vo, ev, vg, vd, vb in sparc:
        def gl(th):
            ml, df, inc = th
            re = rm * df
            gn = np.maximum(df*(vg + ml*vd + 1.4*ml*vb)*km_to_m**2, 1.0)/re
            vm = np.sqrt(nu_p(gn/a0v, pv)*gn*re)/km_to_m
            c2_d = np.sum(((vo*inc - vm)/(ev*inc))**2)
            pri = ((ml-0.5)/0.15)**2 + ((df-1.0)/0.15)**2 + ((inc-1.0)/0.08)**2
            return c2_d + pri
        r = minimize(gl, [0.5, 1.0, 1.0], bounds=[(0.2, 1.0), (0.7, 1.3), (0.8, 1.2)], method='L-BFGS-B')
        ml, df, inc = r.x
        re = rm * df
        gn = np.maximum(df*(vg + ml*vd + 1.4*ml*vb)*km_to_m**2, 1.0)/re
        vm = np.sqrt(nu_p(gn/a0v, pv)*gn*re)/km_to_m
        c2_d = np.sum(((vo*inc - vm)/(ev*inc))**2)
        c2_data_nu.append(c2_d / max(len(rm)-3, 1))
        tot_data += c2_d; tot_obj += r.fun; bic += r.fun + 3.0*np.log(len(rm))
    return np.median(c2_data_nu), tot_data, bic
for lbl, pv, av in [('Sharp Kernel (p=1.00)', 1.0, 1.15e-10), ('Soft Transition (p=0.55)', 0.55, 1.15e-10), ('McGaugh RAR (p=0.25)', 0.25, 1.15e-10)]:
    m, td, b = eval_nuisance_raw(pv, av)
    print(f'{lbl:<26} | Median chi2_data/dof = {m:.3f} | Total chi2_data = {td:.1f} | Total BIC = {b:.1f}')

import os, glob
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import trapezoid
from wavetime_model import c, G, AU_to_m, kpc_to_m, km_to_m, Msun, a0, nu_wavetime
st.set_page_config(page_title='Sharp-Transition QUMOND Gravity Lab', layout='wide')
st.title('Sharp-Transition QUMOND Gravity -- Interactive Physics Lab')
st.markdown('Single Acceleration Scale: $a_0 = 1.15 \\times 10^{-10}\\text{ m s}^{-2}$ | Kernel: $\\nu(x_N) = (1 - e^{-x_N})^{-1/4}$, $x_N = (g_N / a_0)^2$')
tab1, tab2, tab3 = st.tabs(['1. SPARC 171-Galaxy Explorer', '2. EFE & Local Screening', '3. 10-Benchmark Scorecard'])
with tab1:
    files = sorted(glob.glob(os.path.join('data', 'sparc', '*_rotmod.dat')))
    gal_map = {os.path.basename(fp).replace('_rotmod.dat', ''): fp for fp in files}
    names = list(gal_map.keys())
    col_ctrl, col_plot = st.columns([1, 2.4])
    with col_ctrl:
        gal_name = st.selectbox('Select SPARC Galaxy', names, index=names.index('NGC3198') if 'NGC3198' in names else 0)
        ml_disk = st.slider('Stellar Mass-to-Light Ratio (M/L_disk)', 0.20, 1.00, 0.50, 0.02)
    d = np.loadtxt(gal_map[gal_name], comments='#')
    r_kpc, r_m, v_obs, err_v = d[:, 0], d[:, 0]*kpc_to_m, d[:, 1], np.maximum(d[:, 2], 2.0)
    v_bar_sq = np.sign(d[:, 3])*d[:, 3]**2 + ml_disk*d[:, 4]**2 + 1.4*ml_disk*d[:, 5]**2
    v_bar = np.sqrt(np.maximum(v_bar_sq, 0.0))
    g_N = np.maximum(v_bar_sq*km_to_m**2, 1.0)/r_m
    v_wt = np.sqrt(np.maximum(nu_wavetime((g_N/a0)**2)*g_N*r_m, 0.0))/km_to_m
    with col_ctrl:
        st.metric('Reduced Chi-Squared', f'{np.mean(((v_obs - v_wt)/err_v)**2):.2f}')
        st.metric('Outer Rotation Speed', f'{v_wt[-1]:.1f} km/s', f'{v_wt[-1] - v_bar[-1]:+.1f} km/s vs baryons')
    with col_plot:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.errorbar(r_kpc, v_obs, yerr=err_v, fmt='ko', markersize=5, capsize=3, label='SPARC Observed')
        ax.plot(r_kpc, v_bar, ':', color='gray', lw=1.8, label='Newtonian Baryons')
        ax.plot(r_kpc, v_wt, '-', color='#D94E4E', lw=2.5, label='QUMOND Bose-Einstein (0 DM)')
        ax.set_title(f'{gal_name} Rotation Curve', fontweight='bold')
        ax.set_xlabel('Radius r (kpc)')
        ax.set_ylabel('V_rot (km/s)')
        ax.grid(True, alpha=0.25)
        ax.legend()
        st.pyplot(fig)
with tab2:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('### Wide Binaries (+ EFE)')
        s_kau = st.slider('Separation s (kAU)', 1.0, 35.0, 10.0, 0.5)
        g_int = G * Msun / (s_kau * 1000.0 * AU_to_m)**2
        boost_pct = (np.sqrt(nu_wavetime((g_int**2 + (1.8 * a0)**2) / a0**2)) - 1.0) * 100.0
        st.metric('1D Algebraic Boost (Isolated 3D PDE: -0.38% Perp / +0.28% Alig)', f'+{boost_pct:.2f}%', 'Gaia DR3 10 kAU Limit: <= 3.00%')
    with c2:
        st.markdown('### Ultra-Diffuse Galaxies (EFE)')
        d_host_kpc = st.slider('3D Host Distance (kpc)', 40.0, 2000.0, 85.0, 10.0)
        M_df2, a_p = 2.0e8 * Msun, (2.2 / 1.305) * kpc_to_m
        r_df2 = np.linspace(0.05, 15.0, 300) * kpc_to_m
        g_N_df2 = G * M_df2 * r_df2**3 / (r_df2**2 + a_p**2)**1.5 / r_df2**2
        rho_star = (3.0 * M_df2 / (4.0 * np.pi * a_p**3)) * (1.0 + (r_df2 / a_p)**2)**(-2.5)
        g_ext_df2 = (245e3)**2 / (d_host_kpc * kpc_to_m) if d_host_kpc < 1500 else 0.0
        g_efe = nu_wavetime((g_N_df2**2 + g_ext_df2**2) / a0**2) * g_N_df2
        sig_los = np.sqrt(trapezoid(4.0 * np.pi * r_df2**3 * rho_star * g_efe, r_df2) / (3.0 * M_df2)) / km_to_m
        st.metric('1D Dispersion (Isolated 3D Virial PDE: 8.57 km/s)', f'{sig_los:.2f} km/s', 'DF2 Obs at 85 kpc: 8.4 +/- 2.1 km/s')
    with c3:
        st.markdown('### Solar System Screen')
        r_au = st.slider('Heliocentric Distance (AU)', 1.0, 100.0, 1.0, 1.0)
        x_N = (G * Msun / (r_au * AU_to_m)**2 / a0)**2
        st.metric('|nu - 1| Deviation', f'{abs(nu_wavetime(x_N) - 1.0):.2e}', f'x_N = {x_N:.2e}')
with tab3:
    if os.path.exists('outputs/master_scorecard.txt'):
        with open('outputs/master_scorecard.txt', 'r', encoding='utf-8') as f:
            st.code(f.read(), language='text')
    if os.path.exists('outputs/sparc_qumond_showcase.png'):
        st.image('outputs/sparc_qumond_showcase.png')

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Hydrogen Permeation Simulator", layout="wide")

st.title("Hydrogen Diffusion & Trapping Kinetics Simulator")
st.markdown(
    "Interactive 1D numerical model simulating hydrogen permeation through nanostructured protective coatings "
    "(e.g., **Zn-Al-Mg**) based on Fick's diffusion law and Oriani's local equilibrium trapping theory."
)

# Sidebar untuk Input Parameter Fisika
st.sidebar.header("Coating & Material Parameters")
L_um = st.sidebar.slider("Coating Thickness, L (μm)", min_value=5.0, max_value=100.0, value=20.0, step=5.0)
T_celsius = st.sidebar.slider("Temperature, T (°C)", min_value=20, max_value=150, value=25, step=5)
D0 = st.sidebar.number_input("Pre-exponential Diffusivity, D0 (m²/s)", value=1.0e-7, format="%.2e")
Ea_kJ = st.sidebar.slider("Diffusion Activation Energy, Ea (kJ/mol)", min_value=10.0, max_value=50.0, value=25.0, step=1.0)

st.sidebar.header("Nanostructure Trapping Parameters")
Nt_ratio = st.sidebar.slider("Relative Trap Density (NT / NL)", min_value=0.0, max_value=0.05, value=0.01, step=0.002, format="%.3f")
Eb_kJ = st.sidebar.slider("Trap Binding Energy, Eb (kJ/mol)", min_value=10.0, max_value=60.0, value=30.0, step=2.0)
t_max_hours = st.sidebar.slider("Simulation Duration (hours)", min_value=1, max_value=48, value=12, step=1)

# Konstanta Fisika & Perhitungan Parameter Efektif
R = 8.314  # J/(mol*K)
T_K = T_celsius + 273.15
L = L_um * 1e-6  # konversi ke meter
t_max = t_max_hours * 3600.0  # konversi ke detik

# Koefisien difusi kisi (D_L) & koefisien difusi efektif dengan trapping (D_eff)
D_L = D0 * np.exp(-(Ea_kJ * 1000.0) / (R * T_K))
K_trap = np.exp((Eb_kJ * 1000.0) / (R * T_K))
trapping_factor = 1.0 + Nt_ratio * K_trap
D_eff = D_L / trapping_factor

# Solver Numerik Beda Hingga (Explicit Finite Difference Method)
def solve_diffusion(D, L, t_max, nx=60):
    dx = L / (nx - 1)
    dt = 0.4 * (dx ** 2) / D
    nt = int(t_max / dt)
    if nt > 150000:
        nt = 150000
        dt = t_max / nt

    C = np.zeros(nx)
    C[0] = 1.0  # Normalisasi konsentrasi permukaan masuk (C/C0 = 1)
    
    times = np.linspace(0, t_max, nt)
    flux_exit = np.zeros(nt)
    
    for n in range(1, nt):
        C_new = C.copy()
        alpha = D * dt / (dx ** 2)
        C_new[1:-1] = C[1:-1] + alpha * (C[2:] - 2 * C[1:-1] + C[:-2])
        C_new[0] = 1.0
        C_new[-1] = 0.0  # Konsentrasi keluar pada antarmuka substrat (permeation exit)
        C = C_new
        flux_exit[n] = -D * (C[-1] - C[-2]) / dx
        
    J_steady = D * 1.0 / L
    J_norm = flux_exit / J_steady if J_steady > 0 else flux_exit
    return times / 3600.0, J_norm, np.linspace(0, L_um, nx), C

t_pure, J_pure, x_grid, C_pure = solve_diffusion(D_L, L, t_max)
t_trap, J_trap, _, C_trap = solve_diffusion(D_eff, L, t_max)

# Hitung Breakthrough Time (waktu saat J/J_steady mencapai 0.1)
tb_pure = t_pure[np.argmax(J_pure >= 0.1)] if np.any(J_pure >= 0.1) else np.nan
tb_trap = t_trap[np.argmax(J_trap >= 0.1)] if np.any(J_trap >= 0.1) else np.nan

# Tampilkan Metrik Utama
col1, col2, col3 = st.columns(3)
col1.metric("Lattice Diffusivity (D_L)", f"{D_L:.2e} m²/s")
col2.metric("Effective Diffusivity (D_eff)", f"{D_eff:.2e} m²/s")
col3.metric(
    "Breakthrough Time (With Trapping)",
    f"{tb_trap:.2f} hrs" if not np.isnan(tb_trap) else f"> {t_max_hours} hrs",
    delta=f"+{(tb_trap - tb_pure):.2f} hrs delay" if (not np.isnan(tb_trap) and not np.isnan(tb_pure)) else None
)

# Visualisasi Dua Grafik Ilmiah
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Grafik 1: Kurva Permeasi Hidrogen J(t)/J_ss
ax1.plot(t_pure, J_pure, label="Pure Lattice Diffusion (No Trapping)", linestyle="--", color="#1f77b4", linewidth=2)
ax1.plot(t_trap, J_trap, label="With Nanostructure Trapping (Oriani Model)", color="#d62728", linewidth=2.2)
ax1.set_title("Normalized Hydrogen Permeation Flux J(t) / J_steady")
ax1.set_xlabel("Time (hours)")
ax1.set_ylabel("Normalized Flux (J / J_steady)")
ax1.set_ylim(0, 1.05)
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend()

# Grafik 2: Profil Konsentrasi Akhir di Dalam Lapisan
ax2.plot(x_grid, C_pure, label="No Trapping (Final Profile)", linestyle="--", color="#1f77b4", linewidth=2)
ax2.plot(x_grid, C_trap, label="With Trapping (Final Profile)", color="#d62728", linewidth=2.2)
ax2.set_title(f"Hydrogen Concentration Profile at t = {t_max_hours} hrs")
ax2.set_xlabel("Coating Depth, x (μm)")
ax2.set_ylabel("Normalized Concentration (C / C0)")
ax2.set_ylim(0, 1.05)
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend()

plt.tight_layout()
st.pyplot(fig)

st.caption("Developed by Sabrina Diva Bani Aglul | Department of Mechanical Engineering, Tomsk Polytechnic University (TPU)")

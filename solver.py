import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

# -----------------------------------------------------------
# 1. Load colormap from image (fixed indentation)
# -----------------------------------------------------------
def load_colormap_from_image(path):
    img = Image.open(path).convert("RGB")
    arr = np.array(img)

    # collapse width → 1D vertical gradient
    avg_colors = arr.mean(axis=1) / 255.0

    # flip if necessary
    if avg_colors[0].mean() < avg_colors[-1].mean():
        avg_colors = np.flipud(avg_colors)

    return ListedColormap(avg_colors)


# -----------------------------------------------------------
# Rectangular heating profile
# -----------------------------------------------------------
def rectangular_function(x, center, width):
    return np.where(np.abs(x - center) <= width / 2, 1.0, 0.0)


# -----------------------------------------------------------
# 2D heat-diffusion solver
# -----------------------------------------------------------
def run_simulation(phys_params, domain_params, time_params):

    rho = phys_params['rho']
    cp = phys_params['cp']
    k = phys_params['k']
    Q0 = phys_params['Q0']
    a = phys_params['a']
    rect_width = phys_params['rect_width']
    h = phys_params['h']
    T_env = phys_params['T_env']
    T0 = phys_params['T0']

    Lx = domain_params['Lx']
    Lz = domain_params['Lz']
    Nx_approx = domain_params['Nx']
    Nz_approx = domain_params['Nz']
    z_probe_req = domain_params['z_probes']

    t_final = time_params['t_final']
    dt_frac = time_params['dt_frac']

    alpha = k/(rho*cp)

    dx_approx = Lx/(Nx_approx-1)
    dz_approx = Lz/(Nz_approx-1)

    dx = dz = min(dx_approx, dz_approx)
    Nx = int(Lx/dx) + 1
    Nz = int(Lz/dz) + 1

    print(f"Using dx=dz={dx:.3e} m (Nx={Nx}, Nz={Nz})")

    x = np.linspace(0, Lx, Nx)
    z = np.linspace(0, Lz, Nz)

    # -----------------------------
    # Stable dt
    # -----------------------------
    dt_stable = dx*dx/(4*alpha)
    dt = min(dt_frac * dt_stable, 1.0)

    nt = int(np.ceil(t_final/dt))

    print(f"alpha = {alpha:.3e} m^2/s, stable dt ~ {dt_stable:.2f} s, chosen dt = {dt:.2f} s")
    print(f"Time steps: {nt}, total simulated time ~ {nt*dt:.1f} s")

    T = np.ones((Nz, Nx)) * T0

    Q_z_part = Q0 * np.exp(-a * z)
    Q_x_part = rectangular_function(x, center=Lx/2, width=rect_width)
    Q = Q_z_part[:, np.newaxis] * Q_x_part

    iz_probes = np.round(z_probe_req / dz).astype(int)
    iz_probes = np.unique(iz_probes[iz_probes < Nz])
    z_probe_actual = z[iz_probes]
    ix_probe = Nx // 2

    print("Requested z-probes:", z_probe_req)
    print("Actual:", z_probe_actual)

    t_hist = []
    probe_hist = []

    for n in range(nt):
        T_xx = np.zeros_like(T)
        T_zz = np.zeros_like(T)

        T_xx[:,1:-1] = (T[:,2:] - 2*T[:,1:-1] + T[:,:-2]) / (dx*dx)
        T_xx[:,0]     = (T[:,1] - 2*T[:,0] + T[:,1]) / (dx*dx)
        T_xx[:,-1]    = (T[:,-2] - 2*T[:,-1] + T[:,-2]) / (dx*dx)

        T_zz[1:-1,:] = (T[2:,:] - 2*T[1:-1,:] + T[:-2,:]) / (dz*dz)

        # convection top boundary
        T_g = T[1,:] - (2.0 * dz * h / k) * (T[0,:] - T_env)
        T_zz[0,:] = (T[1,:] - 2*T[0,:] + T_g) / (dz*dz)

        # insulated bottom
        T_zz[-1,:] = (T[-2,:] - 2*T[-1,:] + T[-2,:]) / (dz*dz)

        lap = T_xx + T_zz

        T = T + dt * (alpha * lap + Q/(rho*cp))

        if (n % max(1, nt//200) == 0) or n == nt-1:
            t_hist.append(n*dt)
            probe_hist.append(T[iz_probes, ix_probe])

    probe_hist = np.array(probe_hist)

    return T, x, z, Q, t_hist, probe_hist, z_probe_actual, ix_probe


# -----------------------------------------------------------
# Plotting
# -----------------------------------------------------------
def plot_results(T, x, z, Q, t_hist, probe_hist, z_probe_actual, ix_probe):

    plt.figure(figsize=(12, 9))

    # ---------- Plot 1 ----------
    plt.subplot(2,2,1)
    im = plt.imshow(T, origin='upper', aspect='auto',
                    extent=[x.min(), x.max(), z.max(), z.min()],
                    cmap='jet')
    plt.colorbar(im, label='T (K)')
    plt.title('Final temperature field')
    plt.xlabel('x (m)')
    plt.ylabel('z (m)')

    # ---------- Plot 2 ----------
    '''plt.subplot(2,2,2)
    im_q = plt.imshow(Q, origin='upper', aspect='auto',
                      extent=[x.min(), x.max(), z.max(), z.min()],
                      cmap='jet')
    plt.colorbar(im_q, label='Q (W/m^3)')
    plt.title('Volumetric heating Q(x,z)')
    plt.xlabel('x (m)')
    plt.ylabel('z (m)')

    # ---------- Plot 3 ----------
    plt.subplot(2,2,3)
    plt.plot(T[:, ix_probe], z)
    plt.gca().invert_yaxis()
    plt.xlabel('T (K)')
    plt.ylabel('z (m)')
    plt.title('Depth profile')
    plt.grid(True, linestyle=':', alpha=0.7)'''

    # ---------- Plot 4 ----------
    plt.subplot(2,2,4)

    # Custom colors (TC8 → TC3)
    fixed_colors = [
        "#1f77b4",  # 1 cm
        "#ff7f0e",  # 2 cm
        "#2ca02c",  # 3 cm
        "#17becf",  # 4 cm
        "#9467bd",  # 5 cm
        "#bcbd22"   # 6 cm
    ]

    for i in range(probe_hist.shape[1]):
        plt.plot(t_hist, probe_hist[:, i],
                 color=fixed_colors[i],
                 label=f'z = {z_probe_actual[i]:.3f} m',
                 linewidth=2.0)

    plt.xlabel('time (s)')
    plt.ylabel('Temperature (K)')
    plt.title('Probe temperatures')
    plt.legend(fontsize='small')
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    plt.show()


# -----------------------------------------------------------
# Main
# -----------------------------------------------------------
if __name__ == "__main__":

    phys_params = {
        'rho': 1090.0,
        'cp': 3421.0,
        'k': 0.49,
        'Q0': 100000.036,
        'a': 38.99,
        'rect_width': 0.098,
        'h': 10000.0,
        'T_env': 296.15,
        'T0': 296.15
    }

    domain_params = {
        'Lx': 0.38,
        'Lz': 0.19,
        'Nx': 60,
        'Nz': 60,
        'z_probes': np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    }

    time_params = {
        't_final': 600.0,
        'dt_frac': 0.2
    }

    T_final, x, z, Q, t_hist, probe_hist, z_probes, ix_probe = \
        run_simulation(phys_params, domain_params, time_params)

    plot_results(T_final, x, z, Q, t_hist, probe_hist, z_probes, ix_probe)

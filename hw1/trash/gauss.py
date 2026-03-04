from forwards import compute_gz_torch, plot_gz
from plot_data import plot_data
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# ----------------------------
# load observed data (21x21)
# ----------------------------
data_np = np.loadtxt("DATA.txt")
data = torch.tensor(data_np, dtype=torch.float32)
smoothed = gaussian_filter(data_np, sigma=0.5)

device = "cpu"   # change to "cuda" if desired


# ----------------------------
# forward model (DIFFERENTIABLE)
# ----------------------------
def forward_model(p):
    """
    p: torch tensor length 10
    returns torch tensor (21x21)
    """

    rho = p[0:2]   # densities
    x   = p[2:4]
    y   = p[4:6]
    z   = p[6:8]
    r   = p[8:10]

    gz = compute_gz_torch(rho, x, y, z, r, device=device)

    return gz


def plot_fit_diagnostics(observed, simulated):
    residual = simulated - observed
    vmin = min(np.min(observed), np.min(simulated))
    vmax = max(np.max(observed), np.max(simulated))
    rmax = np.max(np.abs(residual))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    im0 = axes[0].imshow(observed, extent=[0, 40, 40, 0], origin='upper', vmin=vmin, vmax=vmax)
    axes[0].set_title('Field Data (Observed)')
    axes[0].set_xlabel('X (m)')
    axes[0].set_ylabel('Y (m)')
    cbar0 = plt.colorbar(im0, ax=axes[0], format='%.2f')
    cbar0.set_label('mGal')

    im1 = axes[1].imshow(simulated, extent=[0, 40, 40, 0], origin='upper', vmin=vmin, vmax=vmax)
    axes[1].set_title('Simulated Data')
    axes[1].set_xlabel('X (m)')
    axes[1].set_ylabel('Y (m)')
    cbar1 = plt.colorbar(im1, ax=axes[1], format='%.2f')
    cbar1.set_label('mGal')

    im2 = axes[2].imshow(residual, extent=[0, 40, 40, 0], origin='upper', cmap='seismic', vmin=-rmax, vmax=rmax)
    axes[2].set_title('Residual (Simulated - Field)')
    axes[2].set_xlabel('X (m)')
    axes[2].set_ylabel('Y (m)')
    cbar2 = plt.colorbar(im2, ax=axes[2], format='%.2f')
    cbar2.set_label('mGal')

    plt.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(5.5, 5.2))
    obs_flat = observed.ravel()
    sim_flat = simulated.ravel()
    ax2.scatter(obs_flat, sim_flat, s=12, alpha=0.7)

    lo = min(np.min(obs_flat), np.min(sim_flat))
    hi = max(np.max(obs_flat), np.max(sim_flat))
    ax2.plot([lo, hi], [lo, hi], 'r--', linewidth=1.5, label='1:1 line')

    corr = np.corrcoef(obs_flat, sim_flat)[0, 1]
    rmse = np.sqrt(np.mean((sim_flat - obs_flat) ** 2))
    ax2.set_title(f'Observed vs Simulated\nRMSE={rmse:.5f} mGal, Corr={corr:.4f}')
    ax2.set_xlabel('Observed (mGal)')
    ax2.set_ylabel('Simulated (mGal)')
    ax2.legend(loc='best')
    ax2.grid(alpha=0.3)
    plt.tight_layout()

    plt.show()


# ----------------------------
# parameter initialization
# ----------------------------
p = torch.tensor([
    -2.5e3, -2.5e3,     # rho
    10.0, 20.0,   # x
    15.0, 28.0,   # y
    40.0, 5.0,     # z
    20.0, 5.0      # r
], dtype=torch.float32, requires_grad=True, device=device)


# optimizer
optimizer = torch.optim.Adam([p], lr=0.5)

# learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10000, gamma=0.5)


# ----------------------------
# training loop
# ----------------------------
for step in range(1):

    optimizer.zero_grad()

    pred = forward_model(p)
    #print(pred)
    #print(data)

    loss = torch.mean((pred - data) ** 2)
    #loss += - (p[0] + p[1]) * 1e-5  # penalty for density

    loss.backward()
    optimizer.step()
    scheduler.step()

    # ---- enforce physical constraints ----
    with torch.no_grad():
        p[0:2].clamp_(-0.01, -5.0e3)   # density negative
        p[2:6].clamp_(0.0, 40.0)  # x,y inside grid
        #p[6:8].clamp_(0.01, 200.0)  # depth positive
        p[6].clamp_(p[8].item(), 200.0)  # depth positive
        p[7].clamp_(p[9].item(), 200.0)  # depth positive
        p[8:10].clamp_(0.01, 40.0) # radius positive

    if step % 100 == 0:
        print(f"step {step:4d}   loss = {loss.item():.6f}")


print("\nOptimized parameters:")
p_opt = p.detach().cpu().numpy()

rho_opt = p_opt[0:2]
x_opt = p_opt[2:4]
y_opt = p_opt[4:6]
z_opt = p_opt[6:8]
r_opt = p_opt[8:10]
rho_z_opt = rho_opt * 3/4 * np.pi * r_opt**3

for i in range(2):
    print(
        f"Body {i+1}: "
        f"rho={rho_opt[i]:9.3f} kg/m^3, "
        f"r={r_opt[i]:7.3f} m, "
        f"x={x_opt[i]:7.3f} m, "
        f"y={y_opt[i]:7.3f} m, "
        f"z={z_opt[i]:7.3f} m, "
        f"mass={rho_z_opt[i]:10.0f} kg."
    )

print(f"Total mass: {np.sum(rho_z_opt):.0f} kg.")


# ----------------------------
# plot result (optional)
# ----------------------------
pred_final = forward_model(p).detach().cpu().numpy()
plot_gz(pred_final)
plot_gz(data)
plot_gz(smoothed)
plot_fit_diagnostics(data_np, pred_final)
#plot_data()

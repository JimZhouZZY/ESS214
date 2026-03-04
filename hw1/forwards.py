import numpy as np
import torch
import math
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from numpy import pi

# unit in kg, m, s
G = 6.6743e-11

def compute_gz(rho, x, y, z, r,
                       x_min=0, x_max=40,
                       y_min=0, y_max=40,
                       x_spacing=2, y_spacing=2,
                       z0=0):

    def dists(x0, y0, z0):
        return(np.sqrt((x-x0)**2 + (y-y0)**2 + (z-z0)**2))

    xs = np.arange(x_min, x_max + x_spacing, x_spacing)
    ys = np.arange(y_min, y_max + y_spacing, y_spacing)
    x_num = len(xs)
    y_num = len(ys)

    g_z = np.zeros((x_num, y_num))

    for i, x0 in enumerate(xs):
        for j, y0 in enumerate(ys):
            R = dists(x0, y0, z0)  # z0 constantly equals to zero
            g_z[i][j] = np.sum(4 / 3 * G * pi * r**3 * rho * z / R**3)

    return g_z

def compute_gz_torch(rho, x, y, z, r,
                     x_min=0, x_max=40,
                     y_min=0, y_max=40,
                     x_spacing=2, y_spacing=2,
                     z0=0,
                     device="cpu"):
    """
    Compute gz using PyTorch tensors.
    Returns in mgal

    Parameters
    ----------
    x, y, z : 1D tensors of observation points
    rho     : density
    r       : sphere radius
    """

    # ensure tensors
    rho = torch.as_tensor(rho, dtype=torch.float32, device=device)
    r   = torch.as_tensor(r,   dtype=torch.float32, device=device)
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    z = torch.as_tensor(z, dtype=torch.float32, device=device)

    # grid coordinates
    xs = torch.arange(x_min, x_max + x_spacing, x_spacing, device=device)
    ys = torch.arange(y_min, y_max + y_spacing, y_spacing, device=device)

    # shape: (Nx, Ny, Npoints)
    dx = x[None, None, :] - xs[:, None, None]
    dy = y[None, None, :] - ys[None, :, None]
    dz = z[None, None, :] - z0

    R = torch.sqrt(dx**2 + dy**2 + dz**2)

    const = 4/3 * G * math.pi * r**3 * rho

    g_z = torch.sum(const * z[None, None, :] / R**3, dim=2)
    g_z_mgal = 100 * 1000 * g_z

    return g_z_mgal

def plot_gz(g_z):
    plt.figure()
    plt.imshow(
        g_z,
        extent=[0, 40, 40, 0],  # flip Y
        origin='upper',
        vmax=-0.05,
        vmin=-0.35
    )
    cbar = plt.colorbar(format='%.4f')
    cbar.set_label('mGal')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('Gravity Anomaly (mGal)')
    plt.show()

# for e.g.
if __name__ == '__main__':
    def make_body(rho=-2500.0, x=20.0, y=20.0, z=5.0, r=5.0):
        return {'rho': rho, 'x': x, 'y': y, 'z': z, 'r': r}

    bodies = [make_body(), make_body()]

    param_defs = [
        ('rho', -3500, -1500),
        ('x', 0, 40),
        ('y', 0, 40),
        ('z', 0.1, 40),
        ('r', 0.1, 20),
    ]

    def bodies_to_arrays():
        rho_vals = np.array([b['rho'] for b in bodies], dtype=float)
        x_vals = np.array([b['x'] for b in bodies], dtype=float)
        y_vals = np.array([b['y'] for b in bodies], dtype=float)
        z_vals = np.array([b['z'] for b in bodies], dtype=float)
        r_vals = np.array([b['r'] for b in bodies], dtype=float)
        return rho_vals, x_vals, y_vals, z_vals, r_vals

    fig, ax = plt.subplots(figsize=(13, 8))
    plt.subplots_adjust(left=0.06, right=0.72, bottom=0.08, top=0.95)

    rho0, x0, y0, z0, r0 = bodies_to_arrays()
    g_z_mgal = 100 * 1000 * compute_gz(rho0, x0, y0, z0, r0)

    im = ax.imshow(g_z_mgal, extent=[0, 40, 40, 0], origin='upper', vmax=-0.05, vmin=-0.35)
    cbar = plt.colorbar(im, ax=ax, format='%.4f')
    cbar.set_label('mGal')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Gravity Anomaly (mGal)')

    body_counter_text = fig.text(0.76, 0.965, f'Bodies: {len(bodies)}', fontsize=10)

    ax_add = fig.add_axes([0.76, 0.90, 0.10, 0.04])
    ax_del = fig.add_axes([0.88, 0.90, 0.10, 0.04])
    btn_add = Button(ax_add, 'Add Body')
    btn_del = Button(ax_del, 'Delete Body')

    slider_axes = []
    sliders = []

    def redraw_map():
        rho_vals, x_vals, y_vals, z_vals, r_vals = bodies_to_arrays()
        g_new = 100 * 1000 * compute_gz(rho_vals, x_vals, y_vals, z_vals, r_vals)
        im.set_data(g_new)
        #g_min, g_max = np.min(g_new), np.max(g_new)
        #if np.isclose(g_min, g_max):
        #    g_min -= 1e-6
        #    g_max += 1e-6
        #im.set_clim(g_min, g_max)
        body_counter_text.set_text(f'Bodies: {len(bodies)}')
        fig.canvas.draw_idle()

    def make_slider_callback(body_index, key):
        def callback(value):
            bodies[body_index][key] = float(value)
            redraw_map()
        return callback

    def rebuild_sliders():
        for slider_ax in slider_axes:
            slider_ax.remove()
        slider_axes.clear()
        sliders.clear()

        total_sliders = max(1, len(bodies) * len(param_defs))
        top = 0.84
        bottom = 0.08
        usable = top - bottom
        slider_height = min(0.028, usable / (total_sliders * 1.5))
        gap = slider_height * 0.5
        y = top

        for body_index, body in enumerate(bodies):
            for key, vmin, vmax in param_defs:
                ax_slider = fig.add_axes([0.76, y, 0.18, slider_height], facecolor='lightgoldenrodyellow')
                slider_label = f'B{body_index + 1} {key}'
                slider = Slider(ax_slider, slider_label, vmin, vmax, valinit=body[key])
                slider.on_changed(make_slider_callback(body_index, key))
                slider_axes.append(ax_slider)
                sliders.append(slider)
                y -= slider_height + gap

            y -= gap * 2

        redraw_map()

    def on_add(_):
        template = bodies[-1] if bodies else make_body()
        bodies.append(make_body(template['rho'], template['x'], template['y'], template['z'], template['r']))
        rebuild_sliders()

    def on_delete(_):
        if len(bodies) <= 1:
            return
        bodies.pop()
        rebuild_sliders()

    btn_add.on_clicked(on_add)
    btn_del.on_clicked(on_delete)

    rebuild_sliders()
    plt.show()

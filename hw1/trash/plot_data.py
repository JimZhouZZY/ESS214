import numpy as np
import matplotlib.pyplot as plt

def plot_data():
    data = np.loadtxt("DATA.txt")

    x_min, x_max = 0, 40
    y_min, y_max = 0, 40

    plt.figure()

    # Since rows go from top (Y=0) to bottom (Y=40),
    # use origin='upper' and flip Y extent
    plt.imshow(
        data,
        extent=[x_min, x_max, y_max, y_min],  # flip Y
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

if __name__ == '__main__':
    plot_data()

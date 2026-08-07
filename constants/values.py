import numpy as np
import matplotlib.pyplot as plt


class CellTypeColors:

    sde_cell_types = [
        '-1.00_spherocyte',
        '-0.67_stomatocyte_II',
        '-0.33_stomatocyte_I',
        '0.00_discocyte',
        '0.33_echinocyte_I',
        '0.67_echinocyte_II',
        '1.00_echinocyte_III',
    ]

    other_cell_types = [
        'A_cell_clusters',
        'B_keratocytes',
        'C_knizocytes',
        'D_multilobate_cells',
        'E_acanthocytes',
    ]

    def __init__(self):
        sde_colors = plt.colormaps['inferno'](np.linspace(0.9, 0.1, len(self.sde_cell_types)))
        other_colors = plt.colormaps['winter'](np.linspace(0.1, 0.7, len(self.other_cell_types)))
        self.colors = {ct: sde_colors[i] for i, ct in enumerate(self.sde_cell_types)}
        self.colors.update({ct: other_colors[i] for i, ct in enumerate(self.other_cell_types)})
        c1 = np.array(self.colors['-0.67_stomatocyte_II'])
        c2 = np.array(self.colors['-0.33_stomatocyte_I'])
        self.colors['-0.50_stomatocyte'] = tuple((c1 + c2) / 2)

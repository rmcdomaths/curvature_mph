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

    # Order of every plot legend (via KNNRBCModel._legend_sort_key), including the merged
    # stomatocyte class. Kept separate from the lists above, whose order sets the colours.
    legend_order = [
        '1.00_echinocyte_III',
        '0.67_echinocyte_II',
        '0.33_echinocyte_I',
        '0.00_discocyte',
        '-0.33_stomatocyte_I',
        '-0.50_stomatocyte',
        '-0.67_stomatocyte_II',
        '-1.00_spherocyte',
    ] + other_cell_types

    def __init__(self):
        sde_colors = plt.colormaps['inferno'](np.linspace(0.9, 0.1, len(self.sde_cell_types)))
        other_colors = ['#8c8c8c', '#0072B2', '#009E73', '#CC79A7', '#BCBD22']
        self.colors = {ct: sde_colors[i] for i, ct in enumerate(self.sde_cell_types)}
        self.colors.update({ct: other_colors[i] for i, ct in enumerate(self.other_cell_types)})
        c1 = np.array(self.colors['-0.67_stomatocyte_II'])
        c2 = np.array(self.colors['-0.33_stomatocyte_I'])
        self.colors['-0.50_stomatocyte'] = tuple((c1 + c2) / 2)

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from constants.specifications import TPlotSpecification, \
    PresetFiltrationSpecifications, PresetVectorizationSpecifications
from constants.values import CellTypeColors


class PlotIntegrals(object):

    def __init__(self, cell_type_files, filtration_specification, plot_specification,
                 features_dir, save_dir, plot_type='mean'):
        self.cell_type_files = cell_type_files
        self.filtration_specification = filtration_specification
        self.plot_specification = plot_specification
        self.features_dir = features_dir
        self.save_dir = save_dir
        self.plot_type = plot_type

    def plot(self):

        filtration_name = self.filtration_specification.name()
        df = pd.read_csv(self.features_dir / f'features_{filtration_name}.csv')

        features = sorted(self.plot_specification.feature_list,
                          key=lambda f: int(f.split('lambda-')[-1]))

        degree = features[0].split('integral_degree-')[1].split('_')[0]

        color_map = CellTypeColors().colors
        cell_types = list(self.cell_type_files.keys())
        sde_cell_types = [ct for ct in CellTypeColors.sde_cell_types if ct in cell_types]
        other_cell_types = [ct for ct in CellTypeColors.other_cell_types if ct in cell_types]

        lambdas = list(range(len(features)))

        fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)

        transform = self.plot_specification.transform

        for cell_type in sde_cell_types + other_cell_types:
            if cell_type not in df['cell_type'].values:
                continue
            color = color_map[cell_type]
            cell_df = df[df['cell_type'] == cell_type][features]
            if transform is not None:
                cell_df = cell_df.apply(transform)
            if self.plot_type == 'all':
                for _, row in cell_df.iterrows():
                    ax.plot(lambdas, row.values, color=color, alpha=0.1, linewidth=0.5)
            means = cell_df.mean().values
            ax.plot(lambdas, means, label=cell_type, color=color)

        ax.set_xlabel(r'Landscape index $i$')
        ax.set_ylabel(rf'Average {degree}th landscape integral $\left(\int \lambda_i^{degree}\right)$')
        ax.set_title(f'{filtration_name} — degree {degree}')
        ax.legend(fontsize=7, ncol=2)

        os.makedirs(self.save_dir, exist_ok=True)
        save_name = f'integrals_{filtration_name}_degree-{degree}.png'
        fig.savefig(self.save_dir / save_name, dpi=150)
        plt.close(fig)
        print(f'Saved: {save_name}')


if __name__ == '__main__':

    from constants.data_file_information import RBCFiles

    base_dir = Path(__file__).absolute().parent.parent
    data_base_dir = base_dir / 'data' / 'examples'
    cell_types_files = RBCFiles(data_base_dir).examples
    output_base_dir = base_dir / 'outputs' / 'examples'
    plots_base_dir = base_dir / 'plots'
    features_dir = base_dir / 'features' / 'training'

    # data_base_dir = Path('/mi/share/scratch/mcdonald/cytoShapeNet-master_v1.0/data/training')
    # cell_types_files = RBCFiles(data_base_dir).training


    cell_type_groups = {
        'all': list(cell_types_files.keys()),
        'sde_only': ['-1.00_spherocyte', '-0.67_stomatocyte_II', '-0.33_stomatocyte_I',
                     '0.00_discocyte', '0.33_echinocyte_I', '0.67_echinocyte_II', '1.00_echinocyte_III'],
        'other_only': ['A_cell_clusters', 'B_keratocytes', 'C_knizocytes',
                       'D_multilobate_cells', 'E_acanthocytes'],
        'echinocytes_only': ['0.00_discocyte', '0.33_echinocyte_I', '0.67_echinocyte_II', '1.00_echinocyte_III']
    }

    for distance_filtration in ['euclidean', 'geodesic']:
        for curvature_type in ['k1', 'k2', 'mean', 'gaussian_prod']:
            for curvature_filtration in ['sublevel', 'superlevel']:

                filtration_specification = PresetFiltrationSpecifications(
                    distance_filtration=distance_filtration,
                    curvature_type=curvature_type,
                    curvature_filtration=curvature_filtration).get()

                vectorization_specification = PresetVectorizationSpecifications('landscapes').get(
                    curvature_type=curvature_type,
                    distance_filtration=distance_filtration)

                filtration_name = filtration_specification.name()

                for di, degree in enumerate([0, 1, 2]):

                    feature_list = [
                        f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}'
                        for lam in range(2, min(40, vectorization_specification.max_levels[di]))
                    ]

                    plot_specification = TPlotSpecification(feature_list=feature_list, name='integrals')

                    for group_name, group_cell_types in cell_type_groups.items():

                        save_dir = plots_base_dir / plot_specification.name / group_name

                        filtered_cell_types_files = {
                            ct: cell_types_files[ct]
                            for ct in group_cell_types
                            if ct in cell_types_files}

                        PlotIntegrals(
                            cell_type_files=filtered_cell_types_files,
                            filtration_specification=filtration_specification,
                            plot_specification=plot_specification,
                            features_dir=features_dir,
                            save_dir=save_dir,
                            plot_type='all'
                        ).plot()
'''
Computes the MPH landscape for file 360 (0.67_echinocyte_II) twice: with the default
curvature range and with a narrow range of -.1 to .1, saving plots to outputs/test_errors.
'''

import os

os.environ['TMPDIR'] = '/scratch/mcdonald/tmp_mph'

from preprocess.bio_data import TRBC
from pathlib import Path
from constants.specifications import (TMPHSpecification, PresetFiltrationSpecifications,
                                      PresetVectorizationSpecifications, TLandscapeSpecification, Routine)
from tda.mph import TMPH
from tda.filtrations import TFiltration
from tda.vectorizations import TVectorize


if __name__ == '__main__':

    base_dir = Path(__file__).absolute().parent.parent

    data_dir = base_dir / 'data' / 'examples' / '0.67_echinocyte_II'
    save_dir = base_dir / 'outputs' / 'test_errors'
    os.makedirs(save_dir, exist_ok=True)

    file_name = '000360.obj'

    filtration_specification = PresetFiltrationSpecifications(
        distance_filtration='euclidean',
        curvature_type='k1',
        curvature_filtration='superlevel').get()

    mph_specification = TMPHSpecification(degrees=[0, 1, 2])
    vectorization_specification = PresetVectorizationSpecifications('landscapes').get(
        curvature_type='k1', distance_filtration='euclidean')

    # --- Run 1: default curvature range (-16, 16) ---
    print('Run 1: default curvature range')
    mph_routine = Routine(do_compute=True, do_save=True, do_load=False, do_plot=False)
    vectorization_routine = Routine(do_compute=True, do_save=True, do_load=False, do_plot=True)

    trbc = TRBC(file_name, data_dir, save_dir)
    t_filtration = TFiltration(t_bio_data=trbc, filtration_specification=filtration_specification)
    t_mph = TMPH(t_filtration=t_filtration, mph_specification=mph_specification, routine=mph_routine)
    TVectorize(t_mph=t_mph, vectorization_specification=vectorization_specification, routine=vectorization_routine)

    os.rename(save_dir / '000360_mpl.png', save_dir / '000360_mpl_default_range.png')
    os.rename(save_dir / '000360_mpl.npz', save_dir / '000360_mpl_default_range.npz')

    # --- Run 2: narrow curvature range (-.5 to .5, scaled by 100 to -5 to 5) ---
    print('Run 2: narrow curvature range (-.5 to .5)')
    narrow_vectorization_specification = TLandscapeSpecification(
        degrees=[0, 1, 2],
        max_levels=[50, 50, 5],
        distance_range=(0, 40),
        curvature_range=(-5, 5),
        resolution=(100, 100))

    mph_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=False)
    vectorization_routine = Routine(do_compute=True, do_save=True, do_load=False, do_plot=True)

    trbc = TRBC(file_name, data_dir, save_dir)
    t_filtration = TFiltration(t_bio_data=trbc, filtration_specification=filtration_specification)
    t_mph = TMPH(t_filtration=t_filtration, mph_specification=mph_specification, routine=mph_routine)
    TVectorize(t_mph=t_mph, vectorization_specification=narrow_vectorization_specification, routine=vectorization_routine)

    os.rename(save_dir / '000360_mpl.png', save_dir / '000360_mpl_narrow_range.png')
    os.rename(save_dir / '000360_mpl.npz', save_dir / '000360_mpl_narrow_range.npz')
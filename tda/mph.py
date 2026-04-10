import multipers as mp
from constants.todo import LRtoImplement
from constants.functions import get_box, do_routine
import pickle

class TMPH(object):

    def __init__(self, t_filtration, mph_specification, routine):
        self.t_filtration = t_filtration
        self.mph_specification = mph_specification
        self.routine = routine

        self.computed = do_routine(self, routine)


    def compute(self):

        if self.t_filtration.filtration_specification.distance_filtration == 'euclidean':

            box = get_box(self.t_filtration.filtration_specification)

            slicer = mp.Slicer(self.t_filtration.filtration, kcritical=False)

            bi_modules = {}
            for degree in self.mph_specification.degrees:
                #minimal_presentation = self.t_filtration.filtration.minpres(degree=degree).to_colexical()  ## needs mpfree C++ package in conda environment
                #bimod = mp.module_approximation(minimal_presentation, box=box)
                minimal_presentation = mp.ops.minimal_presentation(
                    slicer,
                    degree=degree,
                    backend='mpfree',
                )

                bimod = mp.module_approximation(minimal_presentation, box=box)
                bi_modules[degree] = bimod

            return bi_modules

        elif self.t_filtration.filtration_specification.distance_filtration == 'geodesic':
            
            from tda.compute_simplex_tree_from_bifiltration import build_multipers_simplex_tree_from_bifiltration

            box = get_box(self.t_filtration.filtration_specification)

            bifilt = self.t_filtration.filtration
            if self.mph_specification.quantize:
                bifilt = bifilt.quantize(
                    c_bin_size = self.mph_specification.c_bin_size,
                    r_bin_size = self.mph_specification.r_bin_size,
                    c_origin = self.mph_specification.c_bin_origin,
                    r_origin = self.mph_specification.r_bin_origin
                )
            
            simplex_tree = build_multipers_simplex_tree_from_bifiltration(bifilt)
            slicer = mp.Slicer(simplex_tree, kcritical=True)

            one_critical = mp.ops.one_criticalify(
                slicer,
                reduce=False,
                clear=True,
                verbose=False,
            )

            bi_modules = {}
            for degree in self.mph_specification.degrees:
                minimal_presentation = mp.ops.minimal_presentation(
                    one_critical,
                    degree=degree,
                    backend='mpfree',
                )
                bimod = mp.module_approximation(minimal_presentation, box=box)
                bi_modules[degree] = bimod

            return bi_modules

        else:
            raise NotImplementedError(f'A filtration of type {self.t_filtration.filtration_specification.distance_filtration} is not implemented')
        
    def save(self, computed):
        with open(self.t_filtration.t_bio_data.save_dir / f'{self.t_filtration.t_bio_data.file_name}_bimod.pkl', 'wb') as file:
            pickle.dump(computed, file)

    def load(self):
        with open(self.t_filtration.t_bio_data.save_dir / f'{self.t_filtration.t_bio_data.file_name}_bimod.pkl', 'rb') as file:
            return pickle.load(file)
        
    def plot(self, *args, **kwargs):
        return
import multipers as mp
from constants.functions import get_box, do_routine
import pickle

class TMPH(object):

    def __init__(self, t_filtration, mph_specification, routine):
        self.t_filtration = t_filtration
        self.mph_specification = mph_specification
        self.routine = routine

        self.computed_bimods = None
        self.computed_minpres = None
        do_routine(self, routine)


    def compute(self):

        if self.t_filtration.filtration_specification.distance_filtration == 'euclidean':

            box = get_box(self.t_filtration.filtration_specification)

            slicer = mp.Slicer(self.t_filtration.filtration, kcritical=False)

            min_pres = {}
            bi_modules = {}
            for degree in self.mph_specification.degrees:
                minimal_presentation = mp.ops.minimal_presentation(
                    slicer,
                    degree=degree,
                    backend='mpfree',
                )
                min_pres[degree] = minimal_presentation

                if self.mph_specification.compute_targets in {"both", "bimod"}:
                    bimod = mp.module_approximation(minimal_presentation)
                    bi_modules[degree] = bimod

            if self.mph_specification.compute_targets == "minpres":
                bi_modules = None

            self.computed_bimods = bi_modules
            self.computed_minpres = min_pres
            return bi_modules, min_pres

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

            min_pres = {}
            bi_modules = {}
            for degree in self.mph_specification.degrees:
                minimal_presentation = mp.ops.minimal_presentation(
                    one_critical,
                    degree=degree,
                    backend='mpfree',
                )
                min_pres[degree] = minimal_presentation

                if self.mph_specification.compute_targets in {"both", "bimod"}:
                    bimod = mp.module_approximation(minimal_presentation,)
                    bi_modules[degree] = bimod

            if self.mph_specification.compute_targets == "minpres":
                bi_modules = None

            self.computed_bimods = bi_modules
            self.computed_minpres = min_pres
            return bi_modules, min_pres

        else:
            raise NotImplementedError(f'A filtration of type {self.t_filtration.filtration_specification.distance_filtration} is not implemented')
        
    def save(self, computed):
        bimods, minpres = computed

        if bimods is not None:
            with open(self.t_filtration.t_bio_data.save_dir / f'{self.t_filtration.t_bio_data.file_name}_bimod.pkl', 'wb') as file:
                pickle.dump(bimods, file)

        if minpres is not None:
            with open(self.t_filtration.t_bio_data.save_dir / f'{self.t_filtration.t_bio_data.file_name}_minpres.pkl', 'wb') as file:
                pickle.dump(minpres, file)

    def load(self):
        bimod_path = self.t_filtration.t_bio_data.save_dir / f'{self.t_filtration.t_bio_data.file_name}_bimod.pkl'
        minpres_path = self.t_filtration.t_bio_data.save_dir / f'{self.t_filtration.t_bio_data.file_name}_minpres.pkl'
        targets = self.mph_specification.compute_targets

        if targets in {"both", "bimod"}:
            if not bimod_path.is_file():
                raise FileNotFoundError(
                    f"Expected bimodule file at {bimod_path}, but it does not exist."
                )
            with open(bimod_path, 'rb') as file:
                bimods = pickle.load(file)
        else:
            bimods = None

        if targets in {"both", "minpres"}:
            if not minpres_path.is_file():
                raise FileNotFoundError(
                    f"Expected minimal presentation file at {minpres_path}, but it does not exist."
                )
            with open(minpres_path, 'rb') as file:
                minpres = pickle.load(file)
        else:
            minpres = None

        self.computed_bimods = bimods
        self.computed_minpres = minpres
        return bimods, minpres
        
    def plot(self, *args, **kwargs):
        return

import re
import numpy as np
from matplotlib import pyplot as plt

from constants.functions import do_routine
from constants.todo import LRtoImplement


class TFeaturize(object):

    def __init__(self, t_vectorize, routine):

        self.t_vectorize = t_vectorize
        self.routine = routine
        self.computed = do_routine(self, routine)

    def compute(self):

        vector = self.t_vectorize.computed
        features = {}

        if self.t_vectorize.vectorization_specification.vectorization_type == 'landscapes':

            landscapes = vector

            # Compute the integral of every landscape
            for di, degree in enumerate(self.t_vectorize.vectorization_specification.degrees):
                for lambda_k in range(self.t_vectorize.vectorization_specification.max_levels[di]):
                    lk = landscapes[f'landscape_degree_{degree}'][lambda_k]
                    half = lk.shape[1] // 2
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_integral_degree-{degree}_lambda-{lambda_k}_all'] = np.sum(lk)
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_integral_degree-{degree}_lambda-{lambda_k}_upper'] = np.sum(lk[:, half:])
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_integral_degree-{degree}_lambda-{lambda_k}_lower'] = np.sum(lk[:, :half])

            # Compute special integrals

            # Compute two sections of the integral of the 0th degree-1 landscape - finding a 'torus loop' if one exists (only possible with euclidean distance filtration)
            features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-integral_degree-1_lambda-0_A'] = np.sum(landscapes[f'landscape_degree_{1}'][0][10:, 75:100])
            features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-integral_degree-1_lambda-0_B'] = (np.sum(landscapes[f'landscape_degree_{1}'][0][:10, 75:100])
                                                                                                                          + np.sum(landscapes[f'landscape_degree_{1}'][0][:, :75]))

            # Compute special features for the degree-0 and degree-1 landscapes
            for di, degree in enumerate([0, 1]):
                # Compute all quantities from the ith landscape upwards
                all_integrals = np.asarray([np.sum(landscapes[f'landscape_degree_{degree}'][i]) for i in
                                        range(self.t_vectorize.vectorization_specification.max_levels[degree])])

                for min_lambda_k in [0, 1, 2, 3, 4, 5]:
                    integrals = all_integrals[min_lambda_k:]
                    # Compute the sum of all landscapes of that degree (starting from lowest_landscape)
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-integral_degree-{degree}_lambda-{min_lambda_k}+_all'] = np.sum(integrals)
                    # Constrained log-linear fit: intercept fixed at log(integrals[0]) so the
                    # fitted curve always starts at the true first value.
                    # Exclude post-cliff values (< 5% of first) before fitting the slope.
                    x = np.arange(len(integrals))
                    initial_value = float(integrals[0])
                    valid = integrals >= all_integrals[0] * .05
                    if valid.sum() >= 2 and initial_value > 1e-10:
                        x_v = x[valid].astype(float)
                        log_ratio = np.log(integrals[valid] / initial_value)
                        gradient = np.dot(x_v, log_ratio) / np.dot(x_v, x_v)
                        decay_rate = -gradient
                    else:
                        decay_rate = 0.0
                    half_life = np.log(2) / decay_rate if decay_rate > 0 else len(all_integrals) - min_lambda_k
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-decay-initial_degree-{degree}_lambda-{min_lambda_k}+_all'] = initial_value
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-decay-rate_degree-{degree}_lambda-{min_lambda_k}+_all'] = decay_rate
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-decay-halflife_degree-{degree}_lambda-{min_lambda_k}+_all'] = half_life

            return features

        elif self.t_vectorize.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement("Hilbert matrix features not implemented yet")

        else:
            raise NotImplementedError(f'Vectorization of type: {self.t_vectorize.vectorization_specification.vectorization_type} not implemented')

    def save(self):
        raise NotImplementedError('We do not currently save features for each dataset')

    def load(self):
        raise NotImplementedError('We do not currently save or load features for each dataset')

    def plot(self, computed):

        if self.t_vectorize.vectorization_specification.vectorization_type == 'landscapes':
            features = computed
            spec = self.t_vectorize.vectorization_specification
            filtration_name = self.t_vectorize.t_mph.t_filtration.filtration_specification.name()
            t_bio_data = self.t_vectorize.t_mph.t_filtration.t_bio_data
            degrees = spec.degrees
            min_lambda_ks = [0, 1, 2, 3, 4, 5]

            n_degrees = len(degrees)
            fig, axes = plt.subplots(2, n_degrees, figsize=(5 * n_degrees, 8), constrained_layout=True)
            if n_degrees == 1:
                axes = axes[:, np.newaxis]

            colors = plt.colormaps['tab10'](np.linspace(0, 0.9, len(min_lambda_ks)))

            # Row 1: integral vs lambda_k
            for di, degree in enumerate([0, 1]):
                max_level = spec.max_levels[di]
                lambdas = list(range(max_level))
                integrals = [features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}']
                            for lam in lambdas]
                axes[0, di].plot(lambdas, integrals)
                axes[0, di].set_xlabel(r'$\lambda_k$')
                axes[0, di].set_ylabel('Integral')
                axes[0, di].set_title(f'Degree {degree}')

            # Overlay bespoke-integral_degree-d_lambda-l_X features as 'x' markers on row 1
            bespoke_pattern = re.compile(
                rf'mph_{re.escape(filtration_name)}_bespoke-integral_degree-(\d+)_lambda-(\d+)_([a-zA-Z]+)$'
            )
            degree_to_di = {degree: di for di, degree in enumerate(degrees)}
            for key, value in features.items():
                m = bespoke_pattern.match(key)
                if m is None:
                    continue
                feat_degree, feat_lambda, suffix = int(m.group(1)), int(m.group(2)), m.group(3)
                if feat_degree not in degree_to_di:
                    continue
                di = degree_to_di[feat_degree]
                axes[0, di].scatter(feat_lambda, value, marker='x', color='black', s=60, zorder=5)
                axes[0, di].annotate(suffix[0].upper(), (feat_lambda, value),
                                    textcoords='offset points', xytext=(4, 4), fontsize=8)

            # Row 2: actual integrals from min_lambda_k onwards + exponential fit
            for di, degree in enumerate([0, 1]):
                max_level = spec.max_levels[di]
                for ci, min_lam in enumerate(min_lambda_ks):
                    color = colors[ci]
                    x_abs = np.arange(min_lam, max_level)
                    x_rel = x_abs - min_lam

                    integrals = np.array([
                        features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}']
                        for lam in x_abs
                    ])
                    axes[1, di].plot(x_abs, integrals, color=color, linewidth=1, label=f'k={min_lam}')

                    initial_value = features[f'mph_{filtration_name}_bespoke-decay-initial_degree-{degree}_lambda-{min_lam}+_all']
                    decay_rate = features[f'mph_{filtration_name}_bespoke-decay-rate_degree-{degree}_lambda-{min_lam}+_all']
                    fitted = initial_value * np.exp(-decay_rate * x_rel)
                    axes[1, di].plot(x_abs, fitted, color=color, linewidth=0.8, linestyle='--')

                axes[1, di].set_xlabel(r'$\lambda_k$')
                axes[1, di].set_ylabel('Integral')
                axes[1, di].legend(fontsize=7)

            fig.suptitle(f'{t_bio_data.file_num}_{filtration_name}')

            save_path = t_bio_data.save_dir / f'{t_bio_data.file_num}_features.png'
            fig.savefig(save_path, dpi=150)
            plt.close(fig)

        
        elif self.t_vectorize.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement("Hilbert matrix features not implemented yet")

        else:
            raise NotImplementedError(f'Vectorization of type: {self.t_vectorize.vectorization_specification.vectorization_type} not implemented')
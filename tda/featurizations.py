import numpy as np
from matplotlib import pyplot as plt
from scipy import ndimage

from constants.functions import do_routine
from constants.todo import LRtoImplement


class TFeaturize(object):

    def __init__(self, t_vectorize, featurization_specification, routine):

        self.t_vectorize = t_vectorize
        self.featurization_specification = featurization_specification
        self.routine = routine
        self.computed = do_routine(self, routine)

    def compute(self):

        vector = self.t_vectorize.computed
        self.featurization_specification.check_compatible(self.t_vectorize.vectorization_specification)
        name = self.t_vectorize.t_mph.t_filtration.filtration_specification.name()

        vectorization_specification = self.t_vectorize.vectorization_specification

        features = {}
        for feature_fn in self.featurization_specification.feature_functions.values():
            for feature_name, value in feature_fn(vector, vectorization_specification).items():
                features[f'mph_{name}_{feature_name}'] = value

        return features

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
            n_degrees = len(degrees)
            fig, axes = plt.subplots(3, n_degrees, figsize=(5 * n_degrees, 12), constrained_layout=True)
            if n_degrees == 1:
                axes = axes[:, np.newaxis]

            # Row 0: integral vs lambda_k (first 10 only; lambda_0 excluded for degree 0)
            for di, degree in enumerate([0, 1, 2]):
                max_level = spec.max_levels[di]
                start = 1 if degree == 0 else 0
                lambdas = list(range(start, min(max_level, 10)))
                if f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lambdas[0]}_all' in features:
                    integrals = [features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}_all']
                                 for lam in lambdas]
                    axes[0, di].plot(lambdas, integrals)
                    axes[0, di].set_xlabel(r'$\lambda_k$')
                    axes[0, di].set_ylabel('Integral')
                    axes[0, di].set_title(f'Degree {degree}')

            # Overlay upper/lower split integrals as crosses for degrees 0 and 1 only
            for di, degree in enumerate([0, 1]):
                max_level = spec.max_levels[di]
                start = 1 if degree == 0 else 0
                lambdas = list(range(start, min(max_level, 10)))
                if f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lambdas[0]}_upper' in features:
                    upper_vals = [features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}_upper'] for lam in lambdas]
                    lower_vals = [features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}_lower'] for lam in lambdas]
                    axes[0, di].scatter(lambdas, upper_vals, marker='x', color='tab:red',  s=40, zorder=5, label='upper')
                    axes[0, di].scatter(lambdas, lower_vals, marker='x', color='tab:blue', s=40, zorder=5, label='lower')
                    axes[0, di].legend(fontsize=7)

            # Add major/minor crosses at lambda=0 and lambda=1 on the degree-1 subplot
            for lambda_k, marker, color_maj, color_min in [(0, 'x', 'tab:green', 'tab:purple'),
                                                            (1, '+', 'tab:green', 'tab:purple')]:
                major = features.get(f'mph_{filtration_name}_bespoke-split-major_degree-1_lambda-{lambda_k}')
                minor = features.get(f'mph_{filtration_name}_bespoke-split-minor_degree-1_lambda-{lambda_k}')
                if major is not None:
                    axes[0, 1].scatter([lambda_k], [major], marker=marker, color=color_maj, s=80, zorder=6,
                                       label=f'major λ{lambda_k}')
                    axes[0, 1].scatter([lambda_k], [minor], marker=marker, color=color_min, s=80, zorder=6,
                                       label=f'minor λ{lambda_k}')
            axes[0, 1].legend(fontsize=7)

            # Row 1: integral curve (excl λ₀) with half-life and cumulative percentile markers
            pct_colors = {25: 'tab:blue', 50: 'tab:orange', 75: 'tab:green'}
            for di, degree in enumerate([0, 1]):
                max_level = spec.max_levels[di]
                if f'mph_{filtration_name}_integral_degree-{degree}_lambda-1_all' not in features:
                    continue
                integrals = np.array([
                    features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}_all']
                    for lam in range(1, max_level)
                ])
                lambda_ks = np.arange(1, max_level, dtype=float)

                ax = axes[1, di]
                ax2 = ax.twinx()

                ax.plot(lambda_ks, integrals, color='black', linewidth=1, label='integral')

                cumsum = np.cumsum(integrals)
                total = float(cumsum[-1]) if cumsum[-1] > 0 else 1.0
                ax2.plot(lambda_ks, cumsum / total * 100, color='gray', linewidth=0.8,
                         linestyle=':', label='cumul. %')
                ax2.set_ylim(0, 115)
                ax2.set_ylabel('Cumulative %', fontsize=7)
                for pct, color in pct_colors.items():
                    ax2.axhline(pct, color=color, linewidth=0.5, linestyle=':', alpha=0.4)

                halflife = features.get(f'mph_{filtration_name}_bespoke-halflife_degree-{degree}')
                if halflife is not None:
                    ax.axvline(halflife, color='tab:red', linestyle='--', linewidth=1,
                               label=f'½={halflife:.1f}')

                for pct, color in pct_colors.items():
                    val = features.get(f'mph_{filtration_name}_bespoke-pct{pct}_degree-{degree}')
                    if val is not None:
                        ax.axvline(val, color=color, linestyle=':', linewidth=1,
                                   label=f'p{pct}={val:.1f}')

                ax.set_xlabel(r'$\lambda_k$')
                ax.set_ylabel('Integral')
                ax.set_title(f'Degree {degree} decay')
                lines1, labels1 = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6)

            for col in range(2, n_degrees):
                axes[1, col].set_visible(False)

            # Row 2: degree-1 lambda-0 and lambda-1 landscapes with major/minor region outlines
            landscapes = self.t_vectorize.computed
            if landscapes is not None and 'landscape_degree_1' in landscapes:
                box = self.t_vectorize._get_box()
                xlim = [box[0][0], box[1][0]]
                ylim = [box[0][1], box[1][1]]
                ext = (xlim[0], xlim[1], ylim[0], ylim[1])

                for lambda_k in [0, 1]:
                    lk = landscapes['landscape_degree_1'][lambda_k]
                    ax = axes[2, lambda_k]
                    ax.imshow(lk.T, origin='lower', extent=ext, aspect='auto', cmap='viridis')

                    threshold = lk.max() * 0.2
                    mask = lk > threshold
                    labeled, n_comp = ndimage.label(mask)
                    i_max = int(np.argmax(lk[:, -1]))
                    min_distance_offset = int(0.05 * lk.shape[0])
                    if n_comp > 0 and mask[i_max, -1] and i_max >= min_distance_offset:
                        minor_label = int(labeled[i_max, -1])
                        minor_mask = (labeled == minor_label).astype(float)
                        major_mask = ((labeled > 0) & (labeled != minor_label)).astype(float)
                        if major_mask.any():
                            ax.contour(major_mask.T, levels=[0.5], colors=['lime'],
                                       linewidths=[1.5], extent=ext, origin='lower', alpha=0.7)
                        ax.contour(minor_mask.T, levels=[0.5], colors=['magenta'],
                                   linewidths=[1.5], extent=ext, origin='lower', alpha=0.7)
                    elif n_comp > 0:
                        # No minor region — outline everything as major
                        major_mask = (labeled > 0).astype(float)
                        ax.contour(major_mask.T, levels=[0.5], colors=['lime'],
                                   linewidths=[1.5], extent=ext, origin='lower', alpha=0.7)

                    ax.set_title(f'Degree 1, $\\lambda_{lambda_k}$')
                    ax.set_xlabel('Radius')
                    ax.set_ylabel('Curvature')

                for col in range(2, n_degrees):
                    axes[2, col].set_visible(False)

            fig.suptitle(f'{t_bio_data.file_num}_{filtration_name}')

            save_path = t_bio_data.save_dir / f'{t_bio_data.file_num}_features.png'
            fig.savefig(save_path, dpi=150)
            plt.close(fig)

        elif self.t_vectorize.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement("Hilbert matrix features not implemented yet")

        else:
            raise NotImplementedError(f'Vectorization of type: {self.t_vectorize.vectorization_specification.vectorization_type} not implemented')
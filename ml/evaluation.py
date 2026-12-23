import re
import warnings
import numpy as np
import matplotlib.pyplot as plt


class MLComparison(object):

    def __init__(self, performance, results_dir, name='comparison', row_labels=None, column_labels=None,
                 title='Comparison of mean CV score for each filtration type',
                 distance_filtrations=('euclidean', 'geodesic'),
                 curvature_types=('k1', 'k2', 'mean', 'gaussian_prod'),
                 curvature_filtrations=('sublevel', 'superlevel')):
        '''
        row_labels: optional {ml_method: display name} for the row labels.
        column_labels: optional {baseline computation_name: display name} for the
        baseline (non-TDA) column headers, e.g. {'sp_harmonics': 'spherical\\nharmonics'}.
        distance_filtrations/curvature_types/curvature_filtrations: the TDA columns drawn.
        '''
        self.performance = performance
        self.results_dir = results_dir
        self.name = name
        self.row_labels = row_labels or {}
        self.column_labels = column_labels or {}
        self.title = title
        self.distance_filtrations = list(distance_filtrations)
        self.curvature_types = list(curvature_types)
        self.curvature_filtrations = list(curvature_filtrations)

    def plot(self):
        distance_filtrations = self.distance_filtrations
        curvature_types = self.curvature_types
        curvature_filtrations = self.curvature_filtrations

        ml_methods = list(self.performance.keys())

        def parse_filtration(name):
            m = re.match(r'distance-(\w+)-\d+_curvature-(\w+)-(sublevel|superlevel)-\d+', name)
            return (m.group(1), m.group(2), m.group(3)) if m else None

        # Collect TDA feature names (from filtration-keyed entries)
        tda_feature_names = []
        for ml_method in ml_methods:
            for filt_name, feat_dict in self.performance[ml_method].items():
                if parse_filtration(filt_name) is not None:
                    for fn in feat_dict:
                        if fn not in tda_feature_names:
                            tda_feature_names.append(fn)

        # Collect baseline (non-TDA) (computation_name, feature_name) pairs
        baseline_entries = []
        for ml_method in ml_methods:
            for filt_name, feat_dict in self.performance[ml_method].items():
                if parse_filtration(filt_name) is None:
                    for fn in feat_dict:
                        if (filt_name, fn) not in baseline_entries:
                            baseline_entries.append((filt_name, fn))

        # TDA columns: 4-tuple (distance, curvature_type, curvature_filtration, feature_name)
        # Baseline columns: same shape with '' for the middle two levels
        tda_columns = [
            (df, ct, cf, fn)
            for df in distance_filtrations
            for ct in curvature_types
            for cf in curvature_filtrations
            for fn in tda_feature_names
        ]
        baseline_columns = [(comp, '', '', fn) for comp, fn in baseline_entries]
        columns = tda_columns + baseline_columns
        col_index = {col: i for i, col in enumerate(columns)}

        # Build data matrices - mean drives the cell color/primary line, std the second line.
        # Each entry in self.performance is a (mean, std) tuple (see get_cv_stats()); a
        # missing/failed-to-load entry is (None, None) and stays NaN (blank/gray cell).
        n_ml = len(ml_methods)
        n_cols = len(columns)
        data = np.full((n_ml, n_cols), np.nan)
        std_data = np.full((n_ml, n_cols), np.nan)

        for i, ml_method in enumerate(ml_methods):
            for filt_name, feat_dict in self.performance[ml_method].items():
                parsed = parse_filtration(filt_name)
                for feat_name, cv_stats in feat_dict.items():
                    mean, std = cv_stats
                    if mean is None:
                        continue
                    if parsed is not None:
                        key = (parsed[0], parsed[1], parsed[2], feat_name)
                    else:
                        key = (filt_name, '', '', feat_name)
                    if key in col_index:
                        data[i, col_index[key]] = float(mean)
                        if std is not None:
                            std_data[i, col_index[key]] = float(std)

        # Header rows: distance / curvature type / sub-superlevel (the feature name level
        # of each column isn't drawn). Baseline columns get one header cell spanning all
        # of them instead.
        N_HEADER = 3
        COL_W = 0.9
        ROW_H = 0.6

        fig_w = n_cols * COL_W + 4.0
        fig_h = max((n_ml + N_HEADER) * ROW_H + 2.0, 6)

        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.set_xlim(-2.0, n_cols)
        ax.set_ylim(N_HEADER + n_ml, 0)
        ax.axis('off')

        # Best (highest mean) per row - bolded below. A row that is entirely NaN (e.g. a
        # model with no CV stats saved) yields NaN here, which never equals a real val,
        # so nothing in that row gets bolded.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            row_max = np.nanmax(data, axis=1)

        # Data rows
        for i, ml_method in enumerate(ml_methods):
            ry = i + N_HEADER
            ax.text(-0.2, ry + 0.5, self.row_labels.get(ml_method, ml_method),
                    ha='right', va='center', fontsize=11, fontweight='bold')
            for j in range(n_cols):
                val = data[i, j]
                rect = plt.Rectangle((j, ry), 1, 1, facecolor='white', edgecolor='#bbbbbb', linewidth=0.5)
                ax.add_patch(rect)
                if np.isnan(val):
                    ax.text(j + 0.5, ry + 0.5, '–', ha='center', va='center', fontsize=9, color='black')
                    continue
                is_best = val == row_max[i]
                ax.text(j + 0.5, ry + 0.35, f'{val:.3f}', ha='center', va='center', fontsize=9, color='black',
                        fontweight='bold' if is_best else 'normal')
                std = std_data[i, j]
                if not np.isnan(std):
                    ax.text(j + 0.5, ry + 0.7, f'(±{std:.3f})', ha='center', va='center', fontsize=7, color='black')

        # Hierarchical column headers (TDA columns only)
        def get_spans(level):
            tda_cols = columns[:len(tda_columns)]
            if not tda_cols:
                return []
            spans, cur, start = [], tda_cols[0][level], 0
            for j, col in enumerate(tda_cols[1:], 1):
                if col[level] != cur:
                    spans.append((cur, start, j - 1))
                    cur, start = col[level], j
            spans.append((cur, start, len(tda_cols) - 1))
            return spans

        hdr_fontsizes = [11, 10, 8]

        for level in range(N_HEADER):
            for label, start, end in get_spans(level):
                mid = start + (end - start + 1) / 2
                rect = plt.Rectangle((start, level), end - start + 1, 1,
                                     facecolor='white', edgecolor='black', linewidth=0.8)
                ax.add_patch(rect)
                ax.text(mid, level + 0.5, label.replace('_', ' '),
                        ha='center', va='center',
                        fontsize=hdr_fontsizes[level], fontweight='bold', color='black')

        # Baseline column headers - one cell spanning every header row
        for j, (comp, _, _, fn) in enumerate(baseline_columns, len(tda_columns)):
            rect = plt.Rectangle((j, 0), 1, N_HEADER, facecolor='white', edgecolor='black', linewidth=0.8)
            ax.add_patch(rect)
            ax.text(j + 0.5, N_HEADER / 2, self.column_labels.get(comp, comp.replace('_', ' ')),
                    ha='center', va='center', fontsize=hdr_fontsizes[-1], fontweight='bold', color='black')

        ax.text(n_cols / 2, -0.3, self.title, ha='center', va='bottom', fontsize=14, fontweight='bold')

        fig.savefig(self.results_dir / f'{self.name}.png', bbox_inches='tight', dpi=150)
        plt.close(fig)

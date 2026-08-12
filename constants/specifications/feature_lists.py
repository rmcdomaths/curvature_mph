class TPlotSpecification(object):

    def __init__(self, feature_list, name, transform=None):
        self.feature_list = feature_list
        self.name = name
        self.transform = transform


class SpHarmonicsFeatureLists(object):
    def __init__(self, n_harmonics=544):
        self.get = {'sp_harmonics': [f'sp_harmonic_{i}' for i in range(n_harmonics)]}


class TDAFeatureLists(object):
    def __init__(self, filtration_specification, vectorization_specification):

        name = filtration_specification.name()
        degrees = vectorization_specification.degrees
        max_levels = vectorization_specification.max_levels
        min_lambda_ks = list(range(11))

        integrals = [
            f'mph_{name}_integral_degree-{degree}_lambda-{lambda_k}_all'
            for di, degree in enumerate(degrees)
            for lambda_k in range(max_levels[di])
            if not (di == 0 and lambda_k == 0) and not (di == 2 and lambda_k == 0)
        ]

        split_integrals = [
            f'mph_{name}_integral_degree-{degree}_lambda-{lambda_k}_{half}'
            for di, degree in enumerate(degrees)
            for lambda_k in range(max_levels[di])
            for half in ['upper', 'lower']
            if not (di == 0 and lambda_k == 0) and not (di == 2 and lambda_k == 0)
        ]

        bespoke = (
            [f'mph_{name}_bespoke-integral_degree-1_lambda-0_A',
             f'mph_{name}_bespoke-integral_degree-1_lambda-0_B']
            + [f'mph_{name}_bespoke-{feat_type}_degree-{degree}_lambda-{min_lam}+_all'
               for degree in [0, 1]
               for min_lam in [0, 1, 2, 3, 4, 5]
               for feat_type in ['integral', 'decay-initial', 'decay-rate', 'decay-halflife']]
        )

        bespoke2 = (
            [f'mph_{name}_bespoke-split-{component}_degree-1_lambda-{lambda_k}'
             for lambda_k in [0, 1]
             for component in ['major', 'minor']]
            + [f'mph_{name}_bespoke-{feat}_degree-{degree}'
               for degree in [0, 1]
               for feat in ['halflife', 'pct25', 'pct50', 'pct75']]
        )

        sa_to_vol = [f'mph_{name}_integral_degree-{degree}_lambda-{0}_all' for degree in [0, 2]]

        basic_integrals = [f'mph_{name}_integral_degree-0_lambda-1_all',
                           f'mph_{name}_integral_degree-1_lambda-0_all',
                           f'mph_{name}_integral_degree-1_lambda-1_all']

        major_minor = [
            f'mph_{name}_bespoke-split-major_degree-1_lambda-0',
            f'mph_{name}_bespoke-split-minor_degree-1_lambda-0',
        ]

        self.get = {
            'integrals': integrals,
            'split_integrals': split_integrals,
            'bespoke': bespoke,
            'bespoke2': bespoke2,
            'sa_to_vol': sa_to_vol,
            'basic_integrals': basic_integrals,
            'major_minor': major_minor,
        }
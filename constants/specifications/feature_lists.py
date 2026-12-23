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

        # The four integrals used to classify SDE type: Lambda(0,3), Lambda(0,15), Lambda(1,1)
        # and Lambda(1,2). Degree-0 levels count the infinite bar as level 0; degree-1 levels
        # start at 0, so lambda-0 is Lambda(1,1).
        classifier_integrals = [f'mph_{name}_integral_degree-{degree}_lambda-{lambda_k}_all'
                                for degree, lambda_k in [(0, 3), (0, 15), (1, 0), (1, 1)]]

        self.get = {
            'integrals': integrals,
            'classifier_integrals': classifier_integrals,
        }
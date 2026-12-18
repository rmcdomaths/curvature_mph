import numpy as np

# Bare axis-label symbol for each curvature_type, in terms of the two principal
# curvatures kappa_1 <= kappa_2 (not conditioned on sub/superlevel, which doesn't
# change what the quantity *is*).
CURVATURE_TYPE_SYMBOLS = {
    'k1': r'$\kappa_1$',
    'k2': r'$\kappa_2$',
    'mean': r'$(\kappa_1 + \kappa_2)/2$',
    'gaussian_prod': r'$\kappa_1 \cdot \kappa_2$',
}


def curvature_axis_symbol(curvature_type):
    return CURVATURE_TYPE_SYMBOLS[curvature_type]


def get_box(distance_range, curvature_range, curvature_filtration):

    if curvature_filtration == 'superlevel':
        new_curvature_range = (-curvature_range[1], -curvature_range[0])
    elif curvature_filtration == 'sublevel':
        new_curvature_range = curvature_range
    else:
        raise NotImplementedError('Currently only sublevel or superlevel filtrations are implemented')

    box = np.array([[distance_range[0], new_curvature_range[0]], [distance_range[1], new_curvature_range[1]]])

    return box

def mid_anchor(n):
    """Index (and whether it's an exact center) to anchor a mid-of-row/column label to:
    if n is odd there's a single middle index (label at its own center, frac=0.5); if n
    is even, anchor the lower of the two middle indices at its far edge (frac=1.0 for a
    row/right edge, frac=0.0 for a column/bottom edge), which is the shared boundary
    with the next index -- i.e. the true midpoint of the whole row/column.
    """
    lo, hi = (n - 1) // 2, n // 2
    return lo, lo == hi

def curvature_axis_symbol(curvature_type):
    """Mathtext axis-label symbol for a curvature type (plot labels only). """
    symbols = {
        'k1': r'$\kappa_1$',
        'k2': r'$\kappa_2$',
        'mean': r'$(\kappa_1+\kappa_2)/2$',
        'gaussian_prod': r'$\kappa_1\cdot\kappa_2$',
    }
    return symbols.get(curvature_type, curvature_type)

def do_routine(TObject, routine):

    computed = None
    if routine.do_compute:
        computed = TObject.compute()

    if routine.do_save:
        TObject.save(computed)

    if routine.do_load:
        computed = TObject.load()

    if routine.do_plot:
        TObject.plot(computed)

    return computed

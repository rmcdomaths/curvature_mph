import numpy as np

def get_box(distance_range, curvature_range, curvature_filtration):

    if curvature_filtration == 'superlevel':
        new_curvature_range = (-curvature_range[1], -curvature_range[0])
    elif curvature_filtration == 'sublevel':
        new_curvature_range = curvature_range
    else:
        raise NotImplementedError('Currently only sublevel or superlevel filtrations are implemented')

    box = np.array([[distance_range[0], new_curvature_range[0]], [distance_range[1], new_curvature_range[1]]])

    return box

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

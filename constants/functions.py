import numpy as np

def get_box(filtration_specification):

    distance_range = filtration_specification.distance_range

    if filtration_specification.curvature_filtration == 'superlevel':
        new_curvature_range = (-filtration_specification.curvature_range[1],
                               -filtration_specification.curvature_range[0])
    elif filtration_specification.curvature_filtration == 'sublevel':
        new_curvature_range = filtration_specification.curvature_range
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


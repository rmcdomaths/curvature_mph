from dataclasses import dataclass


@dataclass(frozen=True)
class Routine:
    do_compute: bool
    do_save: bool
    do_load: bool
    do_plot: bool

    def __post_init__(self):

        if not self.do_compute and self.do_save:
            raise ValueError('You cannot save if you have not computed first')

        if self.do_compute and not self.do_save and self.do_load:
            raise ValueError('You should not compute, not save, and load')

        if self.do_save and not (self.do_compute or self.do_load):
            raise ValueError('Can not plot as have not computed/loaded anything')


class TSpecification(object):
    def __init__(self):
        pass
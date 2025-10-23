from dataclasses import dataclass
from typing import Literal
from pathlib import Path
import numpy as np
from typing import Optional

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

@dataclass(frozen=True)
class Specification:
    pass

@dataclass(frozen=True)
class MPHLandscapeSpecification(Specification):
    curvature_type: str
    degrees: list[int]
    max_level: int
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    resolution: tuple[int, int] = (100, 100)
    filtration_type: Literal["superlevel", "sublevel"] = "sublevel"
    scale_points: float = 1
    scale_color: float = 1

@dataclass(frozen=True)
class PHSpecification(Specification):
    min_persistence: float
    pass


@dataclass(frozen=True)
class RBCData:
    directory: Path
    is_labelled: bool
    category: Literal['SDE', 'A', 'B', 'C', 'D', 'E', None]
    sde_value: np.float64
    is_sde: bool = None

    def __post_init__(self):

        if not self.is_labelled and ((self.is_sde is not None) | (self.category is not None) | (self.sde_value is not None)):
            raise ValueError("RBC is not labelled but you have given it a label")

        if not self.sde_value in [-1.00, -0.67, -0.33, 0.00, 0.33, 0.67, 1.00]:
            raise ValueError(f'SDE {self.sde_value} value is not valid')



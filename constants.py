from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class LandscapeParams:
    curvature_type: str
    degrees: list[int]
    max_level: int
    xlim: tuple[float, float] 
    ylim: tuple[float, float]
    resolution: tuple[int, int] = (100,100)
    filtration_type: Literal["superlevel", "sublevel"] = "sublevel"
    scale_points: float = 1
    scale_color: float = 1


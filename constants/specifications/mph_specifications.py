from typing import Literal

from .base import TSpecification


class TMPHSpecification(TSpecification):

    def __init__(self,
                 degrees,
                 compute_targets: Literal["both", "bimod", "minpres", "none"] = "both",
                 quantize: bool = False,
                 c_bin_size: float | None = None,
                 r_bin_size: float | None = None,
                 c_bin_origin: float | None = None,
                 r_bin_origin: float | None = None):
        self.degrees = degrees
        self.compute_targets = compute_targets
        self.quantize = quantize
        self.c_bin_size = c_bin_size
        self.r_bin_size = r_bin_size
        self.c_bin_origin = c_bin_origin
        self.r_bin_origin = r_bin_origin

        if self.compute_targets not in {"both", "bimod", "minpres", "none"}:
            raise ValueError(
                f"Unknown compute_targets value: {self.compute_targets}. "
                "Expected one of {'both', 'bimod', 'minpres', 'none'}."
            )

        if quantize:
            if c_bin_size is None or r_bin_size is None:
                raise ValueError("For quantize=True, specification of c_bin_size and r_bin_size is needed")
            if c_bin_origin is None:
                self.c_bin_origin = 0
            if r_bin_origin is None:
                self.r_bin_origin = 0

        super().__init__()
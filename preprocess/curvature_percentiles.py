from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal, Mapping

import numpy as np
import pandas as pd

from constants.functions import do_routine
from preprocess.bio_data import TBioData, TDS, TRBC


CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
DEFAULT_PERCENTILES = np.arange(0.25, 100.25, 0.25)


class TCurvaturePercentiles(object):
    """Compute and store pooled mesh-curvature percentiles at one radius."""

    def __init__(
        self,
        save_dir: Path | str,
        file_prefix: str,
        principal_radius: int,
        routine,
        percentiles: Iterable[float] = DEFAULT_PERCENTILES,
        curvature_types: Iterable[str] = CURVATURE_TYPES,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.file_prefix = file_prefix
        self.principal_radius = principal_radius
        self.percentiles = np.asarray(tuple(percentiles), dtype=float)
        self.curvature_types = tuple(curvature_types)
        self.routine = routine
        self.metadata = None
        self.computed = do_routine(self, routine)

    def compute(self) -> pd.DataFrame:
        """Pool vertex curvatures across the configured meshes."""
        curvature_values = {
            curvature_type: [] for curvature_type in self.curvature_types
        }
        result_metadata = {
            "included_file_nums": [],
            "included_mesh_count": 0,
            "value_counts": {
                curvature_type: 0 for curvature_type in self.curvature_types
            },
        }

        for t_bio_data in self._iter_bio_data():
            result_metadata["included_file_nums"].append(str(t_bio_data.file_num))
            result_metadata["included_mesh_count"] += 1

            for curvature_type in self.curvature_types:
                values = np.asarray(
                    t_bio_data.curvatures[curvature_type], dtype=float
                )
                curvature_values[curvature_type].append(values)
                result_metadata["value_counts"][curvature_type] += int(values.size)

        percentile_data = pd.DataFrame(index=self.percentiles)
        percentile_data.index.name = "percentile"
        for curvature_type in self.curvature_types:
            percentile_data[curvature_type] = np.percentile(
                np.concatenate(curvature_values[curvature_type]),
                self.percentiles,
            )

        self.metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(self.save_dir),
            "principal_radius": self.principal_radius,
            "percentiles": self.percentiles.tolist(),
            "curvature_types": list(self.curvature_types),
            **self._dataset_metadata(),
            "results": result_metadata,
        }
        return percentile_data

    def save(self, computed: pd.DataFrame) -> None:
        """Save the percentile table and its provenance metadata."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        computed.to_csv(self._percentiles_path())
        with self._metadata_path().open("w", encoding="utf-8") as file:
            json.dump(self.metadata, file, indent=2)

    def load(self) -> pd.DataFrame:
        """Load a saved percentile table and its provenance metadata."""
        percentiles_path = self._percentiles_path()
        if not percentiles_path.exists():
            raise FileNotFoundError(
                f"No curvature percentiles found at {percentiles_path}."
            )

        percentile_data = pd.read_csv(percentiles_path).set_index("percentile")
        metadata_path = self._metadata_path()
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as file:
                self.metadata = json.load(file)

        return percentile_data

    def curvature_value_at_percentile(
        self,
        curvature_type: str,
        percentile: float,
    ) -> float:
        if curvature_type not in self.computed.columns:
            raise ValueError(
                "No curvature values found for curvature_type "
                f"{curvature_type!r}."
            )

        percentile = float(percentile)
        if percentile not in self.computed.index:
            raise ValueError(f"Percentile {percentile} was not found.")

        return float(self.computed.loc[percentile, curvature_type])

    def percentile_at_curvature_value(
        self,
        curvature_type: str,
        curvature_value: float,
    ) -> float:
        """Return the pooled percentile of a curvature value.

        Linearly interpolates the tabulated percentiles; values outside the
        tabulated curvature range are clipped to its first or last percentile.
        """
        if curvature_type not in self.computed.columns:
            raise ValueError(
                "No curvature values found for curvature_type "
                f"{curvature_type!r}."
            )

        curvature_values = self.computed[curvature_type].to_numpy(dtype=float)
        if np.any(np.diff(curvature_values) < 0):
            raise ValueError("Tabulated curvature values must be nondecreasing.")
        return float(np.interp(
            float(curvature_value),
            curvature_values,
            self.computed.index.to_numpy(dtype=float),
        ))

    def plot(self, computed: pd.DataFrame) -> None:
        """Plot curvature percentiles."""
        raise NotImplementedError(
            "Curvature-percentile plotting is not implemented."
        )

    def _iter_bio_data(self) -> Iterable[TBioData]:
        raise NotImplementedError(
            "Use a dataset-specific curvature-percentile class to compute."
        )

    def _dataset_metadata(self) -> dict[str, object]:
        return {}

    def _percentiles_path(self) -> Path:
        return self.save_dir / (
            f"{self.file_prefix}_radius-{self.principal_radius}.csv"
        )

    def _metadata_path(self) -> Path:
        return self.save_dir / (
            f"{self.file_prefix}_radius-{self.principal_radius}_metadata.json"
        )


class TRBCCurvaturePercentiles(TCurvaturePercentiles):
    """Curvature percentiles pooled across all included RBC classes."""

    def __init__(
        self,
        data_dir: Path | str,
        save_dir: Path | str,
        cell_types_files: Mapping[str, Iterable[str]],
        principal_radius: int,
        routine,
        percentiles: Iterable[float] = DEFAULT_PERCENTILES,
        curvature_types: Iterable[str] = CURVATURE_TYPES,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.cell_types_files = {
            cell_type: tuple(file_nums)
            for cell_type, file_nums in cell_types_files.items()
        }

        super().__init__(
            save_dir=save_dir,
            file_prefix="curvature_percentiles",
            principal_radius=principal_radius,
            routine=routine,
            percentiles=percentiles,
            curvature_types=curvature_types,
        )

    def _iter_bio_data(self) -> Iterable[TBioData]:
        for cell_type, file_nums in self.cell_types_files.items():
            for file_num in file_nums:
                yield TRBC(
                    file_num=file_num,
                    data_dir=self.data_dir / cell_type,
                    save_dir=self.save_dir,
                    principal_radius=self.principal_radius,
                )

    def _dataset_metadata(self) -> dict[str, object]:
        return {
            "dataset": "red_blood_cells",
            "data_dir": str(self.data_dir),
            "cell_types_files": {
                cell_type: list(file_nums)
                for cell_type, file_nums in self.cell_types_files.items()
            },
            "pooled_across_cell_types": True,
            "curvature_clipping_percentiles": 3,
        }


class TDSCurvaturePercentiles(TCurvaturePercentiles):
    """Curvature percentiles for one dendritic-spine mesh type and radius."""

    def __init__(
        self,
        data_dir: Path | str,
        save_dir: Path | str,
        file_nums: Iterable[str],
        mesh_type: Literal["original", "smooth", "smooth_resized", "flat"],
        principal_radius: int,
        routine,
        percentiles = DEFAULT_PERCENTILES,
        curvature_types = CURVATURE_TYPES,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.file_nums = tuple(file_nums)
        self.mesh_type = mesh_type

        super().__init__(
            save_dir=save_dir,
            file_prefix=f"{mesh_type}_curvature_percentiles",
            principal_radius=principal_radius,
            routine=routine,
            percentiles=percentiles,
            curvature_types=curvature_types,
        )

    def _iter_bio_data(self) -> Iterable[TBioData]:
        for file_num in self.file_nums:
            yield TDS(
                file_num=file_num,
                data_dir=self.data_dir,
                save_dir=self.save_dir,
                mesh_type=self.mesh_type, # type: ignore
                principal_radius=self.principal_radius,
                load_spine_counts=False,
            )

    def _dataset_metadata(self) -> dict[str, object]:
        return {
            "dataset": "dendritic_spines",
            "data_dir": str(self.data_dir),
            "mesh_type": self.mesh_type,
            "spine_file_nums": list(self.file_nums),
            "curvature_clipping_percentiles": 0,
        }

"""Publication gallery of dendritic-spine component-localization failures."""

from __future__ import annotations

import os
from pathlib import Path


from constants.ds.hilbert_count_config import (
    DSHilbertCountConfiguration,
    PAPER_HILBERT_COUNT_CONFIGURATION,
)
from constants.ds.paths import DS_PUBLICATION_FIGURES_DIR
from figures.ds.component_localization_gallery import (
    ComponentLocalizationExample,
    generate_component_localization_gallery,
)


FILE_NUMS = ("d002", "d012", "d014", "d021", "d030", "d031")
DISTANCE_THRESHOLD = 0.5
CURVATURE_THRESHOLD = 26.0
ANNOTATION_MATCH_DISTANCE = 0.12
EXAMPLES = tuple(
    ComponentLocalizationExample(
        file_num,
        (DISTANCE_THRESHOLD, CURVATURE_THRESHOLD),
        title=f"({chr(ord('a') + index)}) {file_num}",
    )
    for index, file_num in enumerate(FILE_NUMS)
)


def generate_component_localization_failure_examples(
    *,
    data_dir: str | Path,
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    publication_save_dir: str | Path | None = None,
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Generate the six-segment component-localization publication figure."""
    if publication_save_dir is None:
        publication_save_dir = DS_PUBLICATION_FIGURES_DIR
    return generate_component_localization_gallery(
        data_dir=data_dir,
        examples=EXAMPLES,
        configuration=configuration,
        annotation_match_distance=ANNOTATION_MATCH_DISTANCE,
        annotation_display="all",
        count_display="bar",
        color_annotations_by_match=True,
        columns=3,
        panel_size=(7.0 / 3, 3.0),
        save_dir=publication_save_dir,
        figure_name="ds_component_localization_failure_examples",
        dpi=dpi,
        save=save,
        show=show,
        close=close,
    )


def main() -> None:
    """Generate the publication figure from the local dendritic-spine data."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error
    result = generate_component_localization_failure_examples(data_dir=data_dir)
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()

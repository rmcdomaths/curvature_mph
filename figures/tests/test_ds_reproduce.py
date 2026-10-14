"""Check recipe coverage and dispatch without rendering or touching scientific outputs."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from figures.ds import reproduce as runner


RECIPE_DIR = Path(runner.__file__).parent


def test_every_runnable_ds_recipe_is_registered():
    runnable = set()
    for path in RECIPE_DIR.glob('*.py'):
        if path.stem == 'reproduce':
            continue
        tree = ast.parse(path.read_text())
        if any(isinstance(node, ast.If) and '__name__' in ast.unparse(node.test)
               for node in tree.body):
            runnable.add(path.stem)
    assert {module for module, _ in runner.ALL_FIGURES.values()} == runnable


@pytest.mark.parametrize('selection', [*runner.FIGURE_GROUPS, *runner.ALL_FIGURES])
def test_dispatch_uses_existing_generator_arguments(selection, monkeypatch, tmp_path):
    expected = runner.FIGURE_GROUPS.get(selection)
    if expected is None:
        expected = {selection: runner.ALL_FIGURES[selection]}
    calls = []

    def load_module(module_name):
        name = next(name for name, (module, _) in expected.items()
                    if module_name == f'figures.ds.{module}')
        module, function = expected[name]
        tree = ast.parse((RECIPE_DIR / f'{module}.py').read_text())
        definition = next(node for node in tree.body
                          if isinstance(node, ast.FunctionDef) and node.name == function)
        accepted = {arg.arg for arg in [*definition.args.args, *definition.args.kwonlyargs]}

        def generate(**kwargs):
            assert set(kwargs) <= accepted
            assert kwargs.get('data_dir') == (None if name == 'curvature-percentiles' else tmp_path)
            output_arg = 'save_dir' if name in runner.LOCALIZATION_OUTPUT_DIRS else 'publication_save_dir'
            assert kwargs[output_arg] == tmp_path / 'exports'
            if name == 'localization-all':
                assert kwargs['file_nums'] == runner.DSFiles.LARGE_FILE_NUMS
            calls.append(name)
            return {'png_path': 'example.png', 'pdf_path': 'example.pdf',
                    'metadata_path': 'example.json', 'manifest_path': 'batch_manifest.json'}

        return SimpleNamespace(**{function: generate})

    monkeypatch.setattr(runner.importlib, 'import_module', load_module)
    runner.reproduce(selection, data_dir=tmp_path, output_dir=tmp_path / 'exports')
    assert calls == list(expected)


@pytest.mark.parametrize('selection', list(runner.ALL_FIGURES))
def test_canonical_output_locations(selection, monkeypatch, tmp_path):
    captured = {}
    _, function = runner.ALL_FIGURES[selection]

    def generate(**kwargs):
        captured.update(kwargs)
        return {'manifest_path': 'batch_manifest.json'}

    monkeypatch.setattr(runner.importlib, 'import_module',
                        lambda _: SimpleNamespace(**{function: generate}))
    runner.reproduce(selection, data_dir=tmp_path)
    argument = 'save_dir' if selection in runner.LOCALIZATION_OUTPUT_DIRS else 'publication_save_dir'
    assert captured[argument] == runner.LOCALIZATION_OUTPUT_DIRS.get(
        selection, runner.DS_PUBLICATION_FIGURES_DIR)


def test_input_validation_and_artifact_only_recipe(monkeypatch, tmp_path):
    monkeypatch.delenv('DENDRITIC_SPINE_DATA_DIR', raising=False)
    with pytest.raises(ValueError, match='Unknown figure selection'):
        runner.reproduce('missing')
    with pytest.raises(ValueError, match='Set DENDRITIC_SPINE_DATA_DIR'):
        runner.reproduce('all')
    with pytest.raises(FileNotFoundError):
        runner.reproduce('supporting', data_dir=tmp_path / 'missing')
    _, function = runner.ALL_FIGURES['curvature-percentiles']
    monkeypatch.setattr(runner.importlib, 'import_module',
                        lambda _: SimpleNamespace(**{function: lambda **kwargs: {}}))
    runner.reproduce('curvature-percentiles')

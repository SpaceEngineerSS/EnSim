"""Translations: the lookup, the catalogs and a window in another language."""

import importlib.util
import json
import string
from pathlib import Path

import pytest

from ensim.ui import i18n

ROOT = Path(__file__).resolve().parents[2]
CODES = [code for code in i18n.LANGUAGES if code != "en"]


def _placeholders(text):
    return {
        (name, spec, conversion)
        for _, name, spec, conversion in string.Formatter().parse(text)
        if name is not None
    }


@pytest.fixture
def scanner():
    spec = importlib.util.spec_from_file_location(
        "update_translations", ROOT / "scripts" / "update_translations.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def texts():
    return json.loads((i18n.LOCALE_DIR / "texts.json").read_text(encoding="utf-8"))


@pytest.fixture
def german():
    # Texts read at import (page titles) keep the language of the first import
    # for the whole session, so every interface module is imported in English first
    import importlib
    import pkgutil

    import ensim.ui

    for module in pkgutil.walk_packages(ensim.ui.__path__, "ensim.ui."):
        if not module.name.endswith("view3d"):
            importlib.import_module(module.name)

    assert i18n.set_language("de") == "de"
    yield i18n.load_catalog("de")
    i18n.set_language("en")


def test_english_is_the_text_itself():
    i18n.set_language("en")
    assert i18n.tr("Liftoff mass") == "Liftoff mass"
    assert i18n.tr("Apogee {height:.1f} m", height=12.345) == "Apogee 12.3 m"


def test_an_unknown_language_means_english():
    assert i18n.set_language("xx") == "en"
    assert i18n.language() == "en"


def test_values_follow_the_translation(monkeypatch):
    monkeypatch.setattr(i18n, "_catalog", {"{a} before {b}": "{b} nach {a}"})
    assert i18n.tr("{a} before {b}", a=1, b=2) == "2 nach 1"


def test_a_broken_translation_falls_back_to_english(monkeypatch):
    monkeypatch.setattr(i18n, "_catalog", {"{a} items": "{count} Stück", "{b} m": "{b m"})
    assert i18n.tr("{a} items", a=3) == "3 items"
    assert i18n.tr("{b} m", b=2) == "2 m"


def test_library_texts_are_translated(monkeypatch):
    catalog = {
        "Apogee": "Gipfel",
        "{stage} separation": "Trennung {stage}",
        "Longitudinal, order {order}": "Längsmode {order}",
        "{mode} - Radial mode": "{mode} - Radialmode",
    }
    monkeypatch.setattr(i18n, "_catalog", catalog)
    assert i18n.core_text("Apogee") == "Gipfel"
    assert i18n.core_text("Booster 1 separation") == "Trennung Booster 1"
    assert i18n.core_text("2nd longitudinal") == "Längsmode 2"
    assert i18n.core_text("4R - Radial mode") == "4R - Radialmode"
    assert i18n.core_text("My own name") == "My own name"


def test_the_source_and_the_text_list_agree(scanner, texts):
    found, problems = scanner.collect()
    assert problems == []
    assert list(found) == list(texts), "run python scripts/update_translations.py --write"


def test_every_listed_library_text_exists_in_the_library():
    from ensim.core.analysis import SWEEP_PARAMETERS
    from ensim.core.drag import SURFACE_FINISHES
    from ensim.core.instability import MODE_DESCRIPTIONS

    for text in (*SWEEP_PARAMETERS.values(), *SURFACE_FINISHES, *MODE_DESCRIPTIONS.values()):
        assert text in i18n.CORE_TEXTS


@pytest.mark.parametrize("code", CODES)
def test_a_catalog_is_complete_and_keeps_the_placeholders(code, texts):
    catalog = json.loads((i18n.LOCALE_DIR / f"{code}.json").read_text(encoding="utf-8"))
    assert list(catalog) == list(texts)
    for text, translation in catalog.items():
        assert translation.strip(), f"{code}: no translation of {text!r}"
        assert _placeholders(translation) == _placeholders(text), f"{code}: {text!r}"
        assert translation.count("&") == text.count("&"), f"{code}: {text!r}"
        assert ("\n" in translation) == ("\n" in text), f"{code}: {text!r}"


@pytest.mark.parametrize("code", CODES)
def test_every_translation_formats(code, texts):
    class Anything:
        def __format__(self, spec):
            return format(1.5, spec) if spec and spec[-1] in "efgd%" else "x"

    catalog = i18n.load_catalog(code)
    for text in texts:
        names = {name for name, _, _ in _placeholders(text)}
        if names:
            catalog[text].format(**dict.fromkeys(names, Anything()))


def test_the_system_language_is_one_ensim_has(qapp):
    assert i18n.system_language() in i18n.available()


def test_a_window_built_in_german_runs_a_flight(german, qapp, tmp_path):
    from PyQt6.QtGui import QAction

    from ensim.ui.settings import Settings
    from ensim.ui.tasks import TaskRunner
    from ensim.ui.windows.main_window import MainWindow, examples_dir

    win = MainWindow(Settings(tmp_path / "settings.ini"), TaskRunner(synchronous=True))
    win.resize(1366, 768)
    win.show()
    try:
        shown = {action.text() for action in win.findChildren(QAction)}
        assert german["&File"] in shown
        assert "&File" not in shown
        assert win.open_path(
            examples_dir() / "two_stage_sounding_rocket.ensim", remember=False, confirm=False
        )
        win.show_section(0)
        win.run_current()
        win.show_section(2)
        win.run_current()
        qapp.processEvents()
        assert win.sections[2]._result.apogee_altitude > 1000.0
    finally:
        win.workspace.project._modified = False
        win.close()


def test_choosing_a_language_is_remembered(window):
    window.set_language("ja")
    assert window.settings.language == "ja"
    window.set_language("")
    assert window.settings.language == ""

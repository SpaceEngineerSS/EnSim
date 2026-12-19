"""Language of the interface.

Every text the user reads goes through :func:`tr` with its English wording,
which is also the key of the translation. A language is one JSON file in
``ui/locale`` that maps the English texts to their translations; a text
without a translation is shown in English.

    tr("Liftoff mass")
    tr("Apogee {height:.1f} m at {time:.1f} s", height=apogee, time=when)

Values are passed by name and formatted by the text itself, so a translation
can put them in another order. The first argument must be a literal:
``scripts/update_translations.py`` finds the texts by reading the source.
Texts that the library writes in English (event names, mode names) are shown
through :func:`core_text`.

The language is set once, when the application starts, before the windows are
built. Units, symbols, propellant names and numbers are not translated, and
numbers keep the decimal point in every language.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

LOCALE_DIR = Path(__file__).resolve().parent / "locale"

# Code and the language's own name, in the order of the menu
LANGUAGES: dict[str, str] = {
    "en": "English",
    "cs": "Čeština",
    "de": "Deutsch",
    "el": "Ελληνικά",
    "es": "Español",
    "fr": "Français",
    "id": "Bahasa Indonesia",
    "it": "Italiano",
    "nl": "Nederlands",
    "pl": "Polski",
    "pt": "Português (Brasil)",
    "sv": "Svenska",
    "tr": "Türkçe",
    "vi": "Tiếng Việt",
    "ru": "Русский",
    "uk": "Українська",
    "ja": "日本語",
    "ko": "한국어",
    "zh": "简体中文",
}

_language = "en"
_catalog: dict[str, str] = {}


def available() -> dict[str, str]:
    """Languages that have a catalog in this installation, with English first."""
    return {
        code: name
        for code, name in LANGUAGES.items()
        if code == "en" or (LOCALE_DIR / f"{code}.json").is_file()
    }


def load_catalog(code: str) -> dict[str, str]:
    """Translations of one language; empty for English or a missing file."""
    path = LOCALE_DIR / f"{code}.json"
    if code == "en" or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Could not read the %s translation: %s", code, error)
        return {}
    return {key: value for key, value in data.items() if isinstance(value, str) and value}


def set_language(code: str) -> str:
    """Use ``code`` from now on; an unknown code means English. Returns the code in use."""
    global _language, _catalog
    if code not in available():
        code = "en"
    _language = code
    _catalog = load_catalog(code)
    return code


def language() -> str:
    """Code of the language in use."""
    return _language


def system_language() -> str:
    """The language of the operating system if EnSim has it, else English."""
    from PyQt6.QtCore import QLocale

    code = QLocale.system().name().split("_")[0].lower()
    return code if code in available() else "en"


def tr(text: str, **values: object) -> str:
    """``text`` in the language in use, with ``values`` filled in by name."""
    translated = _catalog.get(text, text)
    if not values:
        return translated
    try:
        return translated.format(**values)
    except (KeyError, IndexError, ValueError):
        # A broken translation must not take the interface down with it
        return text.format(**values)


def mark(text: str) -> str:
    """Return ``text`` unchanged; it only lists the text for the translators.

    For texts that are written in the library and shown later through
    :func:`core_text`: the library itself stays in English.
    """
    return text


# Texts the library writes that reach the screen or a report
CORE_TEXTS = (
    # Sweep inputs
    mark("O/F"),
    mark("Chamber pressure"),
    mark("Area ratio"),
    # Surface finishes of the drag build-up
    mark("Polished"),
    mark("Smooth paint"),
    mark("Ordinary paint"),
    mark("Rough paint"),
    mark("Unfinished"),
    # Flight events
    mark("Liftoff"),
    mark("Burnout"),
    mark("Main engine burnout"),
    mark("Main engine ignition"),
    mark("Apogee"),
    mark("Drogue"),
    mark("Main parachute"),
    mark("Landing"),
    # Acoustic modes of the chamber
    mark("1st Radial (1R) - Breathing mode"),
    mark("2nd Radial (2R)"),
    mark("1st Tangential (1T) - Spinning mode, most common instability"),
    mark("1st Combined (1T1R)"),
    mark("2nd Tangential (2T)"),
    mark("2nd Combined (2T1R)"),
    mark("3rd Tangential (3T)"),
)

_LONGITUDINAL = re.compile(r"(\d+)(?:st|nd|rd|th) longitudinal")
_MODE = re.compile(r"(\S+) - (Radial|Tangential|Combined) mode")


def core_text(text: str) -> str:
    """A text written by the library, in the language in use.

    Covers the texts of :data:`CORE_TEXTS`, the events of a staged flight
    (``"Booster 1 separation"``) and the generated names of acoustic modes.
    Anything else comes back as it is.
    """
    if text in _catalog:
        return _catalog[text]
    if text.endswith(" separation"):
        return tr("{stage} separation", stage=text[: -len(" separation")])
    if text.endswith(" ignition"):
        return tr("{stage} ignition", stage=text[: -len(" ignition")])
    if text.endswith(" burnout"):
        return tr("{stage} burnout", stage=text[: -len(" burnout")])
    match = _LONGITUDINAL.fullmatch(text)
    if match:
        return tr("Longitudinal, order {order}", order=match[1])
    match = _MODE.fullmatch(text)
    if match:
        kind = {
            "Radial": tr("{mode} - Radial mode", mode=match[1]),
            "Tangential": tr("{mode} - Tangential mode", mode=match[1]),
            "Combined": tr("{mode} - Combined mode", mode=match[1]),
        }
        return kind[match[2]]
    return text

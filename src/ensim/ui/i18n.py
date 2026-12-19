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

The language is set once, when the application starts, before the windows are
built. Units, symbols, propellant names and numbers are not translated, and
numbers keep the decimal point in every language.
"""

from __future__ import annotations

import json
import logging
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

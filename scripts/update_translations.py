"""Collect the texts of the interface and bring the translation files up to date.

    python scripts/update_translations.py            # report only
    python scripts/update_translations.py --write    # update ui/locale/*.json

Texts are found by reading the source: every ``tr("...")`` and
``mark("...")`` call in ``src/ensim/ui``. The first argument has to be a string literal; anything else
is reported as an error, because a text built at run time cannot be
translated.

With ``--write`` each language file gets the texts in source order: existing
translations are kept, new texts are added with an empty translation (shown in
English until filled in), and texts that are gone are dropped. The list of
texts with the place of their first use goes to ``ui/locale/texts.json``, for
translators.

The exit status is 1 when a call cannot be read or a translation has other
placeholders than its text.
"""

from __future__ import annotations

import argparse
import ast
import json
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "ensim" / "ui"
LOCALE = SOURCE / "locale"
sys.path.insert(0, str(ROOT / "src"))


def placeholders(text: str) -> set[str]:
    """Names of the values a text takes, as ``str.format`` reads them."""
    return {
        name.split(".")[0].split("[")[0] for _, name, _, _ in string.Formatter().parse(text) if name
    }


def collect() -> tuple[dict[str, str], list[str]]:
    """Texts with the place of their first use, and what could not be read."""
    texts: dict[str, str] = {}
    problems: list[str] = []
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("tr", "mark")
            ):
                continue
            where = f"{path.relative_to(ROOT).as_posix()}:{node.lineno}"
            first = node.args[0] if node.args else None
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                problems.append(f"{where}: the text is not a string literal")
                continue
            text = first.value
            given = {keyword.arg for keyword in node.keywords if keyword.arg}
            try:
                wanted = placeholders(text)
            except ValueError as error:
                problems.append(f"{where}: {error}: {text!r}")
                continue
            spread = any(keyword.arg is None for keyword in node.keywords)
            if given and (not given <= wanted if spread else wanted != given):
                problems.append(
                    f"{where}: the text takes {sorted(wanted)} but is given {sorted(given)}: {text!r}"
                )
            texts.setdefault(text, where)
    return texts, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the files in ui/locale")
    args = parser.parse_args()
    from ensim.ui.i18n import LANGUAGES

    texts, problems = collect()
    print(f"{len(texts)} texts in {SOURCE.relative_to(ROOT).as_posix()}")
    if args.write:
        LOCALE.mkdir(exist_ok=True)
        (LOCALE / "texts.json").write_text(
            json.dumps(texts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    for code in LANGUAGES:
        if code == "en":
            continue
        path = LOCALE / f"{code}.json"
        old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        new = {text: old.get(text, "") for text in texts}
        missing = [text for text, translation in new.items() if not translation]
        for text, translation in new.items():
            try:
                same = not translation or placeholders(translation) == placeholders(text)
            except ValueError:
                same = False
            if not same:
                problems.append(
                    f"{code}: placeholders differ from the text: {text!r} -> {translation!r}"
                )
        dropped = len(set(old) - set(texts))
        print(
            f"{code}: {len(new) - len(missing)} translated, {len(missing)} missing, {dropped} dropped"
        )
        if args.write:
            path.write_text(
                json.dumps(new, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
            )
    for problem in problems:
        print("ERROR", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

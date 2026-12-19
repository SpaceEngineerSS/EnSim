# Languages

The desktop application speaks nineteen languages. It starts in the language
of the operating system when it has it, and in English otherwise.
*View → Language* chooses another one; the choice applies the next time EnSim
starts.

| | | |
|---|---|---|
| English | Čeština | Deutsch |
| Ελληνικά | Español | Français |
| Bahasa Indonesia | Italiano | Nederlands |
| Polski | Português (Brasil) | Svenska |
| Türkçe | Tiếng Việt | Русский |
| Українська | 日本語 | 한국어 |
| 简体中文 | | |

## What is translated

Menus, forms, tooltips, messages, plot titles and axes, and the HTML and PDF
reports. A report is written in the language of the interface.

These stay as they are in every language:

- units and symbols (`Isp`, `c*`, `Cf`, `O/F`, `Mach`), propellant and material
  names, and the names of methods;
- numbers, which keep the decimal point whatever the language, so `0.3937`
  never becomes `0,3937`;
- project files, CSV and KML exports and their column names, so a file written
  in one language opens in every other and scripts that read exports keep
  working;
- the command line, the Python library and its error messages, and this
  documentation, which are in English.

## How good the translations are

The translations were written with a language model following one glossary of
propulsion and flight terms per language. They have not yet been reviewed by
native-speaking engineers. A wrong or clumsy term is a bug: please report it,
or correct it yourself as described below.

## Correcting or adding a translation

A language is one file, `src/ensim/ui/locale/<code>.json`, that maps each
English text to its translation:

```json
{
 "Liftoff mass": "Startmasse",
 "Apogee {height} {unit} at {time:.1f} s": "Gipfelhöhe {height} {unit} bei {time:.1f} s"
}
```

- The English text is the key; leave it exactly as it is.
- Names in braces are values filled in at run time. Keep them as they are,
  format included. They may move within the sentence.
- `&` marks the letter of a menu shortcut.
- An empty translation shows the English text.

`src/ensim/ui/locale/texts.json` lists every text with the source line where
it is used, which helps when a short label is ambiguous. After editing, check
the file:

```console
$ python scripts/update_translations.py
```

It reports missing translations and translations whose values differ from the
English text. For a new language, add its code and name to `LANGUAGES` in
`src/ensim/ui/i18n.py` and run the script with `--write` to create the file.

Languages written from right to left are not offered yet: the layout does not
mirror.

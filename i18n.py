"""English source texts with optional lang/<code>.json translation catalogs.

Catalogs map English messages to translations and declare their name in _name.
Dynamic messages use str.format placeholders. Data values are never translated.
English needs no catalog.
"""
from __future__ import annotations

import json
from pathlib import Path
from string import Formatter
import tkinter as tk
from tkinter import commondialog, messagebox, ttk

SETTINGS = Path.home() / ".cnk-igb-editor.json"
LANG_DIR = Path(__file__).resolve().parent / "lang"
DEFAULT = "en"

_code: str | None = None
_table: dict[str, str] = {}


def _fields(text: str) -> list:
    """The format fields of a message (name, spec, conversion), in a stable order."""
    return sorted((name, spec or "", conv or "") for _, name, spec, conv in Formatter().parse(text)
                  if name is not None)


def _catalog(code: str) -> dict | None:
    if not code or Path(code).name != code or code in (".", "..") or "." in code:
        return None
    try:
        data = json.loads((LANG_DIR / f"{code}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def languages() -> dict[str, str]:
    """Always offer English; add usable catalogs found on disk."""
    out = {DEFAULT: "English"}
    try:
        files = sorted(LANG_DIR.glob("*.json"))
    except OSError:
        files = []
    for f in files:
        if f.stem == DEFAULT:
            continue
        data = _catalog(f.stem)
        if data is None:
            continue
        name = data.get("_name")
        if isinstance(name, str) and name.strip():  # a catalog names its language; other JSON is not one
            out[f.stem] = name.strip()
    return out


def saved_language() -> str:
    try:
        data = json.loads(SETTINGS.read_text(encoding="utf-8"))
        code = data.get("language", DEFAULT) if isinstance(data, dict) else DEFAULT
        return code if isinstance(code, str) else DEFAULT
    except (OSError, ValueError):
        return DEFAULT


def use(code: str | None = None) -> None:
    """Load the selected catalog; use English if it is unavailable."""
    global _code
    code = code or saved_language()
    if code not in languages():
        code = DEFAULT
    _code = code
    _table.clear()
    if code == DEFAULT:
        return
    for source, text in (_catalog(code) or {}).items():
        if source.startswith("_") or not isinstance(text, str):
            continue
        try:
            if _fields(source) != _fields(text):  # a translation that would lose or invent data is not used
                continue
        except ValueError:
            continue
        _table[source] = text


def tr(text, *args) -> str:
    """Translate a complete English message, then format its data values."""
    if _code is None:
        use()
    if not isinstance(text, str):
        return text
    out = _table.get(text, text)
    if not args:
        return out
    try:
        return out.format(*args)
    except (ValueError, KeyError, IndexError):
        try:
            return text.format(*args)
        except (ValueError, KeyError, IndexError):
            return text


def _translated(options):
    if not isinstance(options, dict):
        return options
    return {k: (tr(v) if k in ("text", "label") and isinstance(v, str) else v) for k, v in options.items()}


def install() -> None:
    """Translate Tk presentation options while retaining data and selection IDs."""
    if _code is None:
        use()
    if getattr(tk, "_cnk_igb_i18n", False):
        return
    tk._cnk_igb_i18n = True
    widget_options_orig = tk.Misc._options

    def widget_options(self, cnf, kw=None):
        return widget_options_orig(self, _translated(cnf), _translated(kw))
    tk.Misc._options = widget_options

    ttk_options_orig = ttk._format_optdict

    def ttk_options(opts, script=False, ignore=None):
        return ttk_options_orig(_translated(opts), script, ignore)
    ttk._format_optdict = ttk_options

    wm_title_orig = tk.Wm.wm_title

    def wm_title(self, string=None):
        return wm_title_orig(self, tr(string) if isinstance(string, str) else string)
    tk.Wm.wm_title = tk.Wm.title = wm_title

    show_orig = messagebox._show

    def show_message(title=None, message=None, _icon=None, _type=None, **options):
        if "detail" in options and isinstance(options["detail"], str):
            options["detail"] = tr(options["detail"])
        return show_orig(tr(title) if isinstance(title, str) else title,
                         tr(message) if isinstance(message, str) else message, _icon, _type, **options)
    messagebox._show = show_message

    dialog_show_orig = commondialog.Dialog.show

    def show_dialog(self, **options):
        for opts in (self.options, options):
            if isinstance(opts.get("title"), str):
                opts["title"] = tr(opts["title"])
            if opts.get("filetypes"):
                opts["filetypes"] = [(tr(a), b) for a, b in opts["filetypes"]]
        return dialog_show_orig(self, **options)
    commondialog.Dialog.show = show_dialog


def selector(parent, settings: dict, save, restart=None) -> ttk.Combobox:
    """Persist the selected installed language before restarting the editor."""
    names = languages()
    codes = list(names)
    current = _code if _code in names else DEFAULT
    var = tk.StringVar(parent, value=names[current])
    box = ttk.Combobox(parent, textvariable=var, values=[names[c] for c in codes], state="readonly", width=12)
    box.language_var = var
    if len(codes) < 2:
        box.configure(state="disabled")

    def picked(_event=None):
        k = box.current()
        code = codes[k] if 0 <= k < len(codes) else DEFAULT
        if code == (_code or DEFAULT):
            return
        settings["language"] = code
        save(settings)
        if restart is not None:
            restart()
        else:
            messagebox.showinfo(tr("Language"), tr("The language changes the next time the editor opens."),
                                parent=parent)
    box.bind("<<ComboboxSelected>>", picked)
    return box

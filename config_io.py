"""
Save and load the app configuration as a JSON file (Track 2).

Pure functions with no Streamlit code. The UI (compare_tab.py) passes in the
rules that say which settings exist and which values are allowed, so a file
that was edited by hand or comes from another version can never put the app
into an invalid state.

Rule kinds
----------
('multi', options)          list of values, each one of `options`
('choice', options)         one value out of `options`
('int', low, high)          whole number between low and high
('bool',)                   true / false
('int_list', low, allow_empty)   text such as "1,12" with whole numbers >= low
"""

import json
import re
from typing import Any, Dict, List, Tuple

APP_ID = "nixtla-forecasting-app"
CONFIG_VERSION = 1


class ConfigError(Exception):
    """The file cannot be used as a configuration. The message is meant to be shown."""


def build_config(settings: Dict[str, Any], mode: str = "compare") -> str:
    """Return the JSON text of a configuration."""
    payload = {"app": APP_ID, "version": CONFIG_VERSION, "mode": mode, "settings": settings}
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _check_value(field: str, value: Any, rule: tuple) -> Tuple[bool, Any, str]:
    """Validate one value. Returns (ok, cleaned_value, note)."""
    kind = rule[0]

    if kind == 'multi':
        if not isinstance(value, list):
            return False, None, f"'{field}' must be a list."
        allowed = [v for v in value if v in rule[1]]
        dropped = [str(v) for v in value if v not in rule[1]]
        note = f"'{field}': ignored unknown values {', '.join(dropped)}." if dropped else ""
        return True, allowed, note

    if kind == 'choice':
        if value in rule[1]:
            return True, value, ""
        return False, None, f"'{field}': '{value}' is not an available option."

    if kind == 'int':
        if isinstance(value, bool) or not isinstance(value, int):
            return False, None, f"'{field}' must be a whole number."
        if not rule[1] <= value <= rule[2]:
            return False, None, f"'{field}' must be between {rule[1]} and {rule[2]}."
        return True, value, ""

    if kind == 'bool':
        if isinstance(value, bool):
            return True, value, ""
        return False, None, f"'{field}' must be true or false."

    if kind == 'int_list':
        low, allow_empty = rule[1], rule[2]
        text = str(value).strip() if value is not None else ""
        if text == "":
            return (True, "", "") if allow_empty else (False, None, f"'{field}' cannot be empty.")
        if not re.fullmatch(r"\d+(\s*,\s*\d+)*", text) or min(int(x) for x in text.split(',')) < low:
            return False, None, f"'{field}' must be whole numbers of {low} or more separated by commas, e.g. 1,12."
        return True, text.replace(" ", ""), ""

    return False, None, f"'{field}': unsupported rule."


def parse_config(text: str, rules: Dict[str, Tuple[str, tuple]]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Read a configuration file and check every value.

    Parameters
    ----------
    text : str
        Content of the JSON file.
    rules : dict
        {field name: (session-state key, rule)}.

    Returns
    -------
    (updates, notes)
        `updates` maps session-state keys to checked values; `notes` lists the
        settings that were ignored and why. Valid settings are applied even if
        others are ignored.

    Raises
    ------
    ConfigError
        If the file is not JSON or was not saved by this app.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise ConfigError("This file is not valid JSON. Load a file saved with 'Save configuration'.")

    if not isinstance(data, dict) or data.get('app') != APP_ID or not isinstance(data.get('settings'), dict):
        raise ConfigError("This file was not saved by this app. Load a file saved with 'Save configuration'.")
    version = data.get('version', 1)
    if not isinstance(version, int) or version > CONFIG_VERSION:
        raise ConfigError("This configuration was saved by a newer version of the app and cannot be loaded.")

    updates: Dict[str, Any] = {}
    notes: List[str] = []
    for field, value in data['settings'].items():
        if field not in rules:
            notes.append(f"Ignored unknown setting '{field}'.")
            continue
        key, rule = rules[field]
        ok, cleaned, note = _check_value(field, value, rule)
        if ok:
            updates[key] = cleaned
        if note:
            notes.append(note)
    if not updates:
        raise ConfigError("The file has no settings that can be applied.")
    return updates, notes

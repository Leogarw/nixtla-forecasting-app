"""
Language support (English / Spanish) for the interface.

`t(text)` returns the Spanish version of `text` when Spanish is selected and the text itself
otherwise, so any text without a translation is shown in English and nothing can break.
Only the interface is translated (titles, labels, buttons, tabs, short help texts and
messages). The long written readings of the Data Explorer and Forecast Insights stay in English.
"""

import textwrap

import streamlit as st

LANGUAGES = {'English': 'en', 'Español': 'es'}
LANG_KEY = 'lang_choice'

try:
    from translations_es import ES
except Exception:          # the translations are optional: without them the app is simply in English
    ES = {}


def _normalize(text: str) -> str:
    """Same text without the indentation of triple-quoted strings."""
    return textwrap.dedent(text).strip() if '\n' in text else text


_ES_NORMALIZED = {_normalize(k): v for k, v in ES.items()}


def current_language() -> str:
    try:
        return LANGUAGES.get(st.session_state.get(LANG_KEY, 'English'), 'en')
    except Exception:
        return 'en'


def t(text: str) -> str:
    """Translate an interface text (English is the default)."""
    if current_language() != 'es':
        return text
    return _ES_NORMALIZED.get(_normalize(text), text)


def language_selector() -> None:
    """The English / Español switch, at the top of the sidebar."""
    st.sidebar.radio("Language / Idioma", list(LANGUAGES.keys()), horizontal=True, key=LANG_KEY)

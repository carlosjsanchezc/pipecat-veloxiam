"""Tests de detección de idioma (pipeline/lang.py).

Correr: .venv/bin/python -m pytest tests/
"""

from types import SimpleNamespace

import pytest

from pipeline.lang import LanguageSwitcher, transcription_languages


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("REPLY_LANGUAGES", "es,en")
    for v in ("LANGUAGE_SWITCH_MIN_WORDS", "LANGUAGE_SWITCH_FAST_WORDS", "LANGUAGE_SWITCH_SHARE"):
        monkeypatch.delenv(v, raising=False)


def frame(*words, text=None, language=None):
    """TranscriptionFrame mínimo: words = [(palabra, idioma Deepgram), ...]."""
    ws = [SimpleNamespace(word=w.lower().strip(".,?!"), punctuated_word=w, language=l) for w, l in words]
    alt = SimpleNamespace(words=ws)
    return SimpleNamespace(
        result=SimpleNamespace(channel=SimpleNamespace(alternatives=[alt])),
        text=text if text is not None else " ".join(w for w, _ in words),
        language=language,
    )


def test_hello_tagged_hindi_counts_as_english():
    assert transcription_languages(frame(("Hello.", "hi"))) == {"en": 1}


def test_misheard_spanish_tagged_italian_is_spanish():
    # "en la zona Kissimmee" oído como "Nella zona Kissimi" con lang=it
    counts = transcription_languages(frame(("Nella", "it"), ("zona", "it"), ("Kissimi.", "it")))
    assert counts == {"es": 1}  # "zona" por léxico; "Nella" desconocida; nombre propio fuera


def test_proper_noun_does_not_count():
    counts = transcription_languages(frame(("Quiero", "es"), ("Orlando", "en")))
    assert counts == {"es": 1}


def test_disallowed_language_ignored_without_lexicon():
    assert transcription_languages(frame(("ciao", "it"), ("grazie", "it"))) == {}


def test_fallback_without_word_list():
    f = SimpleNamespace(result=None, text="hello there", language="hi")
    assert transcription_languages(f) == {"en": 2}


def test_log_scenario_hello_then_spanish():
    """Llamada del log: saludo en es, el usuario dice "Hello." y luego habla español."""
    sw = LanguageSwitcher()
    lang = "es"
    new = sw.observe(transcription_languages(frame(("Hello.", "hi"))), lang)
    assert new == "en"  # primer turno: basta "Hello"
    lang = new
    counts = transcription_languages(frame(("Nella", "it"), ("zona", "it"), ("Kissimi.", "it")))
    assert sw.observe(counts, lang) is None  # una palabra en es: no cambia a ciegas
    assert sw.observe(transcription_languages(frame(("Busco", "es"), ("una", "es"), ("casa", "es"))), lang) is None
    assert sw.observe(transcription_languages(frame(("Con", "es"), ("tres", "es"), ("cuartos", "es"))), lang) == "es"


def test_single_word_mid_call_never_switches():
    sw = LanguageSwitcher()
    sw.observe({"es": 4}, "es")
    for _ in range(3):
        assert sw.observe({"en": 1}, "es") is None


def test_long_turn_switches_immediately():
    sw = LanguageSwitcher()
    sw.observe({"es": 3}, "es")
    assert sw.observe({"en": 7}, "es") == "en"


def test_two_consecutive_turns_needed():
    sw = LanguageSwitcher()
    sw.observe({"es": 3}, "es")
    assert sw.observe({"en": 3}, "es") is None
    assert sw.observe({"en": 2}, "es") == "en"


def test_pending_reset_by_turn_in_current_language():
    sw = LanguageSwitcher()
    sw.observe({"es": 3}, "es")
    assert sw.observe({"en": 3}, "es") is None
    assert sw.observe({"es": 3}, "es") is None
    assert sw.observe({"en": 3}, "es") is None


def test_mixed_turn_without_clear_majority_does_not_switch():
    sw = LanguageSwitcher()
    assert sw.observe({"en": 3, "es": 3}, "es") is None


def test_italian_never_switches_with_default_languages():
    sw = LanguageSwitcher()
    assert sw.observe({"it": 9}, "es") is None

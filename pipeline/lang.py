"""Idioma de la conversación: códigos, detección por turno y cambio de idioma.

Deepgram ``multi`` etiqueta cada palabra con un idioma, pero en llamadas
cortas se equivoca a menudo: "Hello." sale como ``hi`` (hindi) y un español
mal oído ("Nella zona Kissimi") como ``it``. Por eso:

1. Solo cuentan los idiomas de ``REPLY_LANGUAGES`` (por defecto es,en). Una
   etiqueta fuera de esa lista no se descarta sin más: la palabra se reclasifica
   con un léxico corto de palabras inequívocas (hello→en, hola→es), y si no
   está en el léxico se ignora.
2. Las palabras del léxico mandan sobre la etiqueta de Deepgram.
3. Los nombres propios (mayúscula a mitad de frase, fuera del léxico) no
   cuentan: "Kissimmee" no dice nada del idioma.
4. ``LanguageSwitcher`` aplica histéresis: el primer turno del usuario fija el
   idioma (basta "Hello"); después hace falta un turno largo claramente en el
   idioma nuevo, o dos turnos seguidos en él.
"""

import os
import re
from collections import Counter
from typing import Iterable, Optional

from pipecat.frames.frames import TranscriptionFrame
from pipecat.transcriptions.language import Language


def to_language(code: str, default: Language = Language.ES) -> Language:
    """'es' -> Language.ES, 'es-419' -> Language.ES_419 (o base 'es'), etc."""
    if not code:
        return default
    try:
        return Language(code)
    except ValueError:
        try:
            return Language(code.split("-")[0])
        except ValueError:
            return default


def base_code(code) -> str:
    return str(getattr(code, "value", code) or "").split("-")[0].strip().lower()


def reply_languages() -> set[str]:
    """Idiomas a los que puede cambiar la respuesta según lo que detecta Deepgram."""
    raw = os.getenv("REPLY_LANGUAGES") or "es,en"
    return {base_code(c) for c in raw.split(",") if c.strip()}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# --------------------------------------------------------------------------- #
# Léxico de palabras inequívocas (solo palabras que no existen en el otro
# idioma: nada de "no", "me", "a", "ok", "son"...).
# --------------------------------------------------------------------------- #
_LEXICON: dict[str, set[str]] = {
    "en": set(
        """
        hello hi hey yes yeah yep thanks thank please sorry goodbye
        the i i'm im you your you're what where when why how who which
        is are was were am be been it's it this that these those there here
        and but or with without for from about of to on at by into
        my mine we our they their he she his her him them
        want wanna need looking look find buy rent sell house home apartment
        bedroom bedrooms bathroom bathrooms price budget city
        would could should can can't cannot do does did don't doesn't have has had
        will just like know think speak english call talk tell help
        good great fine morning afternoon evening night
        """.split()
    ),
    "es": set(
        """
        hola sí gracias favor perdón disculpe adiós chao
        el los las del al que qué cómo dónde donde cuándo cuando cuál cuánto
        cuántos cuántas quién por para pero también entonces ahora
        es está están estoy soy eres somos tengo tiene tienen tenemos
        quiero quisiera necesito busco buscando buscar comprar alquilar vender
        casa apartamento departamento zona cuartos habitaciones dormitorios
        baño baños precio presupuesto ciudad
        yo usted ustedes nosotros mi mis su sus tu tus
        un una unos unas y o con sin muy más menos aquí allí ahí
        bueno buena buenos buenas días tardes noches claro vale listo
        hablar hablo habla español llamar ayuda puedo puede sería
        """.split()
    ),
}
# Variantes sin tilde ("si", "como", "donde"... ya incluidas cuando no chocan).
_LEXICON["es"] |= {"si", "que", "como", "cual", "cuanto", "cuantos", "aqui", "alli", "dias", "perdon", "espanol", "esta", "estan"}

_WORD_RE = re.compile(r"[^\w'áéíóúüñ]+", re.UNICODE)


def _clean(word: str) -> str:
    return _WORD_RE.sub("", (word or "").lower().replace("’", "'"))


def lexicon_language(word: str, allowed: Iterable[str]) -> Optional[str]:
    """Idioma de una palabra según el léxico, si es inequívoca y está permitido."""
    w = _clean(word)
    if not w:
        return None
    hits = [lang for lang in allowed if w in _LEXICON.get(lang, ())]
    return hits[0] if len(hits) == 1 else None


def classify_words(words: list[tuple[str, Optional[str]]], allowed: set[str]) -> Counter:
    """Cuenta palabras por idioma permitido.

    ``words``: lista de (texto tal cual lo puntuó Deepgram, etiqueta de idioma).
    """
    counts: Counter = Counter()
    for i, (text, tag) in enumerate(words):
        lex = lexicon_language(text, allowed)
        if lex:
            counts[lex] += 1
            continue
        stripped = (text or "").strip()
        # Nombre propio: mayúscula a mitad de frase y fuera del léxico.
        if i > 0 and stripped[:1].isupper():
            continue
        lang = base_code(tag)
        if lang in allowed:
            counts[lang] += 1
        # Etiqueta fuera de REPLY_LANGUAGES ("hi", "it"...) y palabra
        # desconocida: no aporta evidencia.
    return counts


def transcription_languages(frame: TranscriptionFrame) -> Counter:
    """Palabras por idioma permitido de una transcripción final de Deepgram."""
    allowed = reply_languages()
    try:
        raw_words = frame.result.channel.alternatives[0].words or []
    except (AttributeError, IndexError, TypeError):
        raw_words = []
    words = [
        (
            getattr(w, "punctuated_word", None) or getattr(w, "word", "") or "",
            getattr(w, "language", None),
        )
        for w in raw_words
    ]
    if not words and frame.text:
        tag = base_code(frame.language) if frame.language else None
        words = [(t, tag) for t in frame.text.split()]
    return classify_words(words, allowed)


class LanguageSwitcher:
    """Decide, turno a turno, si la conversación cambia de idioma.

    - Primer turno del usuario: cambia si el idioma dominante tiene al menos
      ``LANGUAGE_SWITCH_SHARE`` de las palabras (basta "Hello.").
    - Después: cambia de inmediato con ``LANGUAGE_SWITCH_FAST_WORDS`` palabras
      del idioma nuevo; con al menos ``LANGUAGE_SWITCH_MIN_WORDS`` necesita dos
      turnos seguidos en ese idioma; con menos, nunca.
    """

    def __init__(self):
        self.user_turns = 0
        self.pending: Optional[str] = None

    def observe(self, counts: Counter, current: str) -> Optional[str]:
        """Devuelve el idioma nuevo si hay que cambiar, o None."""
        first_turn = self.user_turns == 0
        self.user_turns += 1

        allowed = reply_languages()
        candidates = Counter({l: n for l, n in counts.items() if l in allowed and n > 0})
        total = sum(candidates.values())
        if not total:
            return None
        lang, words = candidates.most_common(1)[0]
        if lang == base_code(current):
            self.pending = None
            return None
        if words / total < _env_float("LANGUAGE_SWITCH_SHARE", 0.6):
            self.pending = None
            return None
        if first_turn or words >= _env_int("LANGUAGE_SWITCH_FAST_WORDS", 5):
            self.pending = None
            return lang
        if words < _env_int("LANGUAGE_SWITCH_MIN_WORDS", 2):
            return None
        if self.pending == lang:
            self.pending = None
            return lang
        self.pending = lang
        return None


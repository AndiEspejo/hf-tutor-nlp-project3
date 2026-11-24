import pytest

from hf_tutor.agents.i18n import CATALOG, DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, text


def test_spanish_is_the_default_and_both_languages_are_supported() -> None:
    assert DEFAULT_LANGUAGE == "es"
    assert SUPPORTED_LANGUAGES == ("es", "en")


def test_every_language_defines_exactly_the_same_keys() -> None:
    assert set(CATALOG) == set(SUPPORTED_LANGUAGES)
    assert CATALOG["es"].keys() == CATALOG["en"].keys()


def test_text_returns_the_message_for_the_language() -> None:
    assert text("es", "page_student") == "Estudiante"
    assert text("en", "page_student") == "Student"
    assert text("es", "page_teacher") == "Docente"
    assert text("en", "page_teacher") == "Teacher"


def test_text_fills_placeholders() -> None:
    assert text("en", "unclear", last="C").endswith(
        'Reply with a letter (A-C), or say "skip" to leave this question.'
    )
    assert "(A-D)" in text("es", "unclear", last="D")


def test_text_rejects_unknown_languages_and_keys() -> None:
    with pytest.raises(ValueError, match="unsupported language 'fr'; use one of: es, en"):
        text("fr", "page_student")
    with pytest.raises(KeyError):
        text("es", "no_such_key")

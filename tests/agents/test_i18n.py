import pytest

from hf_tutor.agents.i18n import MESSAGES, text


def test_the_catalog_is_a_single_flat_mapping_of_spanish_messages() -> None:
    assert MESSAGES
    assert all(isinstance(key, str) and isinstance(value, str) for key, value in MESSAGES.items())


def test_text_returns_the_spanish_message_for_a_known_key() -> None:
    assert text("page_student") == "Estudiante"


def test_text_fills_placeholders() -> None:
    assert "(A-D)" in text("unclear", last="D")
    assert text("unclear", last="C").endswith(
        'Responde con una letra (A-C) o escribe "saltar" para dejar esta pregunta.'
    )
    assert text("turn_error", error="boom") == "No pude responder: boom"


def test_text_raises_for_an_unknown_key() -> None:
    with pytest.raises(KeyError):
        text("no_such_key")

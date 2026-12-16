import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src import emotion_engine


def valid_response():
    return {
        "emotional_state": {
            "stress": 0.7,
            "anxiety": 0.6,
            "motivation": 0.5,
            "fatigue": 0.8,
            "social_connection": 0.4,
        },
        "topics": ["deadlines"],
        "linguistic_signals": ["worry"],
        "context": ["academic pressure"],
        "confidence": 0.85,
    }


def mock_client(output_text):
    client = MagicMock()
    client.interactions.create.return_value = SimpleNamespace(
        output_text=output_text
    )
    return client


def test_analyze_returns_validated_state(monkeypatch):
    text = "I am worried about my upcoming deadlines."
    client = mock_client(json.dumps(valid_response()))
    monkeypatch.setattr(emotion_engine, "_get_client", lambda: client)

    result = emotion_engine.analyze(text)

    assert result["text"] == text
    assert result["emotional_state"]["stress"] == 0.7
    assert result["confidence"] == 0.85
    client.interactions.create.assert_called_once()


def test_analyze_rejects_empty_input(monkeypatch):
    monkeypatch.setattr(
        emotion_engine,
        "_get_client",
        lambda: pytest.fail("Client should not be created"),
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        emotion_engine.analyze("   ")


def test_analyze_rejects_empty_gemini_response(monkeypatch):
    client = mock_client("")
    monkeypatch.setattr(emotion_engine, "_get_client", lambda: client)

    with pytest.raises(RuntimeError, match="empty response"):
        emotion_engine.analyze("A journal entry")


def test_analyze_rejects_invalid_json(monkeypatch):
    client = mock_client("{invalid json")
    monkeypatch.setattr(emotion_engine, "_get_client", lambda: client)

    with pytest.raises(ValidationError):
        emotion_engine.analyze("A journal entry")

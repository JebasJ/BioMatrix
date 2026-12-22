"""Fixtures for tests that use synthetic wildlife observations."""

import pytest


@pytest.fixture
def empty_occurrence_sample(monkeypatch):
    """Exercise fusion with no geographic matches or downloaded GBIF records."""
    monkeypatch.setattr("src.ecology.occurrence_index", dict)

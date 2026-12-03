"""Regression tests for live planner section IDs."""

import pytest

from evidenceroute.research.agentic.state import ResearchTask


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1A", "item_1a"),
        ("1", "item_1"),
        ("7", "item_7"),
        ("Item 1A", "item_1a"),
        ("item_1a", "item_1a"),
    ],
)
def test_normalize_section_ids(raw, expected):
    task = ResearchTask(
        query="Export control risks",
        section_ids=[raw],
    )

    assert task.section_ids == [expected]


def test_duplicate_section_ids():
    task = ResearchTask(
        query="Export control risks",
        section_ids=["1A", "item_1a"],
    )

    assert task.section_ids == ["item_1a"]


def test_no_section_filter():
    task = ResearchTask(query="Export control risks")

    assert task.section_ids is None

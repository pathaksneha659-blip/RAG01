"""Offline tests for evaluation metric helpers."""

import pytest

from scripts.evaluate import retrieval_hit


def test_retrieval_hit_requires_both_expected_filename_and_page() -> None:
    expected = [{"filename": "guide.pdf", "page_number": 2}]

    assert retrieval_hit(expected, [{"filename": "guide.pdf", "page_number": 2}])
    assert not retrieval_hit(expected, [{"filename": "guide.pdf", "page_number": 3}])
    assert not retrieval_hit(expected, [{"filename": "other.pdf", "page_number": 2}])


def test_evaluation_dataset_contains_twenty_questions() -> None:
    from scripts.evaluate import load_dataset

    assert len(load_dataset()) == 20

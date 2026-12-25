"""A pytest plugin that applies a lesson's "break it" edit to the engine, for the test that checks the exercise.

    INFERSCALE_BREAK=rope python -m pytest tests/test_rope.py -p scripts.guide.breakit

It replaces the function named by the lesson's `target` in the test module with the edited copy compiled from the
real source, so the lesson's claim about which tests fail can be checked by running them.
"""

import importlib
import os

import pytest

from scripts.guide import core


@pytest.fixture(autouse=True)
def apply_break_it(monkeypatch, request):
    lesson_id = os.environ["INFERSCALE_BREAK"]
    lesson = importlib.import_module("scripts.guide.lessons." + lesson_id.replace("-", "_")).LESSON
    b = lesson["break_it"]
    edited = core.changed_namespace(b.get("file", lesson["module"]), b["old"], b["new"])[b["target"]]
    monkeypatch.setattr(request.module, b["target"], edited)

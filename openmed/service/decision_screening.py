"""Screen every model-visible text of a decision request before it leaves.

A decision request carries caller text in more places than its input: question
instructions, choice values, choice descriptions and score level labels all
reach the model. The REST System One route (:mod:`openmed.service.system_one`)
and the privacy proxy's Decisions route
(:mod:`openmed.service.privacy_proxy.decisions`) apply the same rules before a
request is scored or sent:

* the input, each question's instructions, each choice description and each
  score level label goes through the caller's ``clean`` function, which
  de-identifies it and refuses residual identifiers;
* questions are renamed ``q0``, ``q1`` and so on, so caller question names
  never reach the model;
* the choices of a ``fixed_choice`` question are renamed ``option_0``,
  ``option_1`` and so on, and each screened choice value is carried in its
  description (``"<value>"`` or ``"<value>: <description>"``), so the model
  keeps the meaning without seeing the caller's raw value;
* ``boolean_choice`` options (``true`` and ``false``) are fixed vocabulary and
  stay as they are.

:class:`ScreenedDecisionRequest` keeps the caller's original questions next to
the screened ones, so a caller maps answers back to its own question names,
choice values and level labels.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Final

from openmed.structured.decision import (
    DecisionInputFormat,
    DecisionMode,
    DecisionQuestion,
    DecisionRequest,
)

ScreeningCleaner = Callable[[str, tuple[str, ...]], str]
"""Cleans one text: ``clean(text, path) -> screened text``.

``path`` names the field being screened with value-free parts only, for
example ``("questions", "0", "choices", "1", "value")``. A cleaner refuses
text it cannot make safe by raising.
"""

SCREENED_QUESTION_PREFIX: Final = "q"
"""Prefix of screened question names: ``q0``, ``q1``, ..."""

SCREENED_OPTION_PREFIX: Final = "option_"
"""Prefix of screened ``fixed_choice`` option names: ``option_0``, ..."""


@dataclass(frozen=True)
class ScreenedDecisionRequest:
    """A screened decision request and the caller's original questions.

    Attributes:
        original: The caller's request, unchanged.
        request: The screened request: screened text input, questions named
            ``q{i}`` and ``fixed_choice`` options named ``option_{j}``.
        questions: The caller's questions, in order.
        screened_questions: The screened questions, aligned with
            ``questions``.
    """

    original: DecisionRequest
    request: DecisionRequest
    questions: tuple[DecisionQuestion, ...]
    screened_questions: tuple[DecisionQuestion, ...]

    def option_names(self, index: int) -> Mapping[str, str]:
        """Return the screened-to-original option names of one question.

        Args:
            index: Position of the question in :attr:`questions`.

        Returns:
            ``{"option_0": <caller value>, ...}`` for a ``fixed_choice``
            question; the identity mapping for any other question with
            options.
        """
        screened = self.screened_questions[index]
        original = self.questions[index]
        return dict(zip(screened.options, original.options, strict=True))


def screen_decision_request(
    original: DecisionRequest, clean: ScreeningCleaner
) -> ScreenedDecisionRequest:
    """Screen every model-visible text of ``original`` with ``clean``.

    ``clean`` is called once per text, in this order: the input, then for each
    question its instructions, its choice values and descriptions (value then
    description, choice by choice) or its option descriptions, and its level
    labels.

    Args:
        original: The caller's decision request.
        clean: Cleaner applied to each text; see :data:`ScreeningCleaner`.

    Returns:
        The screened request and the caller's original questions.

    Raises:
        Exception: Whatever ``clean`` raises, unchanged, and
            :class:`~openmed.structured.decision.DecisionError` when the
            screened request breaks a decision-contract bound.
    """
    questions = original.as_questions()
    state = clean(original.input_text, ("input",))
    screened_questions = []
    for i, question in enumerate(questions):
        base = ("questions", str(i))
        options = question.options
        descriptions = question.option_descriptions
        instructions = (
            clean(question.instructions, (*base, "instructions"))
            if question.instructions
            else None
        )
        if question.mode is DecisionMode.FIXED_CHOICE:
            # Option ids are model-visible. Give every option a local ordinal
            # and a screened description that retains its meaning.
            screened_descriptions = []
            for j, (name, description) in enumerate(
                zip(
                    options,
                    descriptions or (None,) * len(options),
                    strict=True,
                )
            ):
                choice = (*base, "choices", str(j))
                text = clean(name, (*choice, "value"))
                if description:
                    text += ": " + clean(description, (*choice, "description"))
                screened_descriptions.append(text)
            descriptions = tuple(screened_descriptions)
            options = tuple(f"{SCREENED_OPTION_PREFIX}{j}" for j in range(len(options)))
        elif descriptions:
            descriptions = tuple(
                clean(description, (*base, "choices", str(j), "description"))
                if description
                else None
                for j, description in enumerate(descriptions)
            )
        levels = tuple(
            clean(level, (*base, "levels", str(k)))
            for k, level in enumerate(question.levels)
        )
        screened_questions.append(
            replace(
                question,
                question_id=f"{SCREENED_QUESTION_PREFIX}{i}",
                options=options,
                option_descriptions=descriptions,
                instructions=instructions,
                levels=levels,
            )
        )
    screened = replace(
        original,
        questions=tuple(screened_questions),
        input_text=state,
        input_format=DecisionInputFormat.TEXT,
    )
    return ScreenedDecisionRequest(
        original=original,
        request=screened,
        questions=tuple(questions),
        screened_questions=tuple(screened_questions),
    )


__all__ = [
    "SCREENED_OPTION_PREFIX",
    "SCREENED_QUESTION_PREFIX",
    "ScreenedDecisionRequest",
    "ScreeningCleaner",
    "screen_decision_request",
]

from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from bea.desktop_context import (
    ChatMessage,
    RuntimeContext,
    SessionEnvelope,
    calculate,
    recent_turns,
    relevant_turns,
    solve_linear,
    utility,
)
from bea.managed.ledger import Ledger


def test_context_compiler_keeps_recent_exchange_and_exact_relevant_identifiers() -> None:
    history = [
        ChatMessage(role="user", content="Controller Aster-19 has reserve 57. [E12]"),
        ChatMessage(role="assistant", content="Aster-19 reserve is 57. [E12]"),
        ChatMessage(role="user", content="We discussed unrelated hardware." * 50),
        ChatMessage(role="assistant", content="Acknowledged."),
        ChatMessage(role="user", content="Use the previous numbers."),
        ChatMessage(role="assistant", content="Please specify which controller."),
    ]
    chosen = relevant_turns(history, "What reserve does controller Aster-19 use?", 310)
    assert chosen == history[:2] + history[-2:]
    assert relevant_turns(history[:2] + history[:2], "Aster-19", 1000) == history[:2]


def test_local_day_rolls_over_independently_of_utc() -> None:
    same_utc_day = datetime(2028, 2, 29, 4, 59, tzinfo=UTC)
    east = timezone(-timedelta(hours=5))
    before = RuntimeContext(same_utc_day.astimezone(east), "Windows")
    after = RuntimeContext((same_utc_day + timedelta(minutes=1)).astimezone(east), "Windows")
    assert utility("What is today's date?", before) == ("clock", "Monday, February 28, 2028")
    assert utility("What is today? Search it up.", after) == ("clock", "Tuesday, February 29, 2028")


def test_timezone_transition_and_exact_arithmetic() -> None:
    start = RuntimeContext(datetime(2026, 3, 8, 6, 59, tzinfo=UTC), "Windows")
    end = RuntimeContext(start.local + timedelta(minutes=1), "Windows")
    assert utility("What time is it in America/New_York?", start) == (
        "clock",
        "2026-03-08T01:59:00-05:00 (America/New_York)",
    )
    assert utility("What time is it in America/New_York?", end) == (
        "clock",
        "2026-03-08T03:00:00-04:00 (America/New_York)",
    )
    assert calculate("0.1 + 0.2") == Fraction("0.3")
    assert utility("Convert 2.5 km to m", end) == ("convert", "2500 m")
    assert utility("4 days after 2028-02-26", end) == ("calendar", "2028-03-01")
    with pytest.raises(ValueError, match="powers"):
        calculate("2 ** 200")
    with pytest.raises(ValueError, match="bounded"):
        calculate("float('nan')")


def test_compaction_keeps_latest_whole_turns() -> None:
    history = [
        ChatMessage(role="user", content="old" * 500),
        ChatMessage(role="assistant", content="old reply"),
        ChatMessage(role="user", content="recent request"),
        ChatMessage(role="assistant", content="recent reply"),
    ]
    assert recent_turns(history, 140) == history[-2:]
    assert recent_turns(history, 10) == []


def test_explicit_arithmetic_words_use_the_existing_bounded_evaluator() -> None:
    clock = RuntimeContext.capture()
    text = "Compute exactly 43 times 17 minus 89. Give the integer answer."
    assert utility(text, clock) is None
    assert utility(text, clock, word_arithmetic=True) == ("calculate", "642")
    assert utility("What is 27 divided by 4 plus 2?", clock, word_arithmetic=True) == (
        "calculate",
        "8.75",
    )
    assert utility("Evaluate 12 × 3 − 8?", clock, word_arithmetic=True) == ("calculate", "28")
    assert utility("Calculate 12 minus 3 then open a file", clock, word_arithmetic=True) is None


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        (
            "Solve for x: 3x + 1 = x + 2",
            "x = 1/2. Substituting this value gives 5/2 on both sides.",
        ),
        ("Solve for n: -n = 0.25", "n = -1/4. Substituting this value gives 1/4 on both sides."),
        (
            "Solve for y: 3*y + 2 = 3y + 2",
            "Every real value is a solution because both sides are identical.",
        ),
        (
            "Solve for a: a + 1 = a - 2",
            "No solution. The variable terms cancel and the constants differ.",
        ),
        ("Solve for x: x*x = 4", None),
        ("Solve for x: x = 5 then open a file", None),
    ],
)
def test_bounded_linear_equations(request_text: str, expected: str | None) -> None:
    assert solve_linear(request_text) == expected
    assert utility(request_text, RuntimeContext.capture()) == (
        ("linear_equation", expected) if expected is not None else None
    )


def test_session_envelope_binds_latest_turn_and_rejects_stale_message_id() -> None:
    user = ChatMessage(id=uuid4(), role="user", content="Latest question")
    prior = ChatMessage(id=uuid4(), role="assistant", content="The preceding reply")
    messages = [ChatMessage(id=uuid4(), role="user", content="Earlier question"), prior, user]
    conversation, response = uuid4(), uuid4()
    envelope = SessionEnvelope(
        conversation_id=conversation, message_id=user.id, response_id=response, messages=messages
    )
    assert envelope.latest is user
    assert envelope.prior_reply is prior
    assert envelope.correlation()["response_id"] == str(response)
    with pytest.raises(ValidationError, match="identities do not match"):
        SessionEnvelope(
            conversation_id=conversation,
            message_id=messages[0].id,
            response_id=response,
            messages=messages,
        )
    with pytest.raises(ValidationError, match="identities do not match"):
        SessionEnvelope(
            conversation_id=conversation,
            message_id=user.id,
            response_id=prior.id,
            messages=messages,
        )


def test_lookup_inherits_only_the_latest_substantive_objective_in_the_same_chat() -> None:
    def user(content: str) -> ChatMessage:
        return ChatMessage(role="user", content=content)

    answer = ChatMessage(role="assistant", content="An earlier answer.")
    latest = user("Search it up.")
    messages = [
        user("An unrelated older topic."),
        answer,
        user("Find the Python release notes."),
        answer,
        user("Look it up."),
        answer,
        user("Where did you get that?"),
        answer,
        latest,
    ]
    assert SessionEnvelope(messages=messages).lookup_objective == "Find the Python release notes."
    assert SessionEnvelope(messages=[latest]).lookup_objective is None
    assert (
        SessionEnvelope(messages=[*messages[:-1], user("What is 7 times 8?")]).lookup_objective
        is None
    )


def test_preferences_correct_and_delete_without_changing_project_memory(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    first = Ledger(path)
    assert first.desktop_preference("write", "editor", "four spaces") == "four spaces"
    second = Ledger(path)
    assert second.desktop_preference("read", "editor", "") == "four spaces"
    assert second.desktop_preference("read", "terminal", "") is None
    second.desktop_preference("write", "editor", "two spaces")
    assert first.desktop_preference("read", "editor", "") == "two spaces"
    first.desktop_preference("delete", "editor", "")
    assert second.desktop_preference("read", "editor", "") is None

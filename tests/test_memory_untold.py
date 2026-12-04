"""The decisions of his that no turn is told, kept in the record of a real Postgres: with no ordinal, under the key of
their owner's generation and position, listed by kind and found by no recall."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from agents.member import SetTurnStateRefusal

from personas.entries import NO_TURNS_KEPT, HistoryDelta, Unanswered, entry_from_stored
from personas.failures import StaleGenerationError
from personas.memory import PostgresHistoryStore
from tests.support.history import TABLE, a_statement, said
from tests.support.postgres import kept_record

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from personas.config import DatabaseTarget

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

AGENT = "agent-mozart"
OTHER_AGENT = "agent-ada"
ROW_COLUMNS = "ordinal, kind, app, place_kind, place_id, generation, own, speaker, owner_generation, untold_seq"


@pytest.fixture
async def histories(database: DatabaseTarget) -> AsyncIterator[PostgresHistoryStore]:
    store = PostgresHistoryStore(database)
    yield store
    await store.close()


def stated(first: int, *decisions) -> HistoryDelta:
    """A delta that hands the record the decisions, the first of them at the position ``first``."""
    return HistoryDelta(0, (), 0, (), 0, untold_first=first, untold=tuple(decisions))


async def test_a_decision_is_kept_without_an_ordinal_as_his_own_in_its_place_under_its_owners_generation(
    histories, database
):
    mine = await histories.take_over(AGENT)
    statement = a_statement()

    await histories.write(AGENT, mine, stated(0, statement), NO_TURNS_KEPT)

    assert kept_record(database, ROW_COLUMNS) == [
        (None, "turn_state", statement.app, TABLE.kind, TABLE.id, None, True, None, mine, 0)
    ]


async def test_a_decision_is_kept_with_its_arguments_and_the_apps_refusal_or_the_code_of_its_failure(
    histories, database
):
    mine = await histories.take_over(AGENT)
    refused = a_statement(thinking=False, outcome=SetTurnStateRefusal.NOT_HELD)
    failed = a_statement(outcome=Unanswered("network_failure"))

    await histories.write(AGENT, mine, stated(0, refused, failed, a_statement()), NO_TURNS_KEPT)

    rows = sorted(kept_record(database, "untold_seq, entry"))
    assert [(entry["statement"], entry["outcome"]) for _, entry in rows] == [
        ({"place": {"kind": "table", "id": "table-1"}}, "not_held"),
        ({"place": {"kind": "table", "id": "table-1"}, "thinking": True}, {"code": "network_failure"}),
        ({"place": {"kind": "table", "id": "table-1"}, "thinking": True}, None),
    ]


async def test_decisions_handed_over_again_after_an_unknown_outcome_are_kept_once_and_the_next_ones_after_them(
    histories, database
):
    mine = await histories.take_over(AGENT)
    first, second, third = a_statement(), a_statement(thinking=False), a_statement()
    await histories.write(AGENT, mine, stated(0, first, second), NO_TURNS_KEPT)

    await histories.write(AGENT, mine, stated(0, first, second, third), NO_TURNS_KEPT)

    assert sorted(kept_record(database, "untold_seq")) == [(0,), (1,), (2,)]


async def test_a_new_owner_keeps_its_first_decision_beside_the_one_the_owner_before_him_kept(histories, database):
    earlier = await histories.take_over(AGENT)
    await histories.write(AGENT, earlier, stated(0, a_statement()), NO_TURNS_KEPT)
    later = await histories.take_over(AGENT)

    await histories.write(AGENT, later, stated(0, a_statement()), NO_TURNS_KEPT)

    assert sorted(kept_record(database, "owner_generation, untold_seq")) == [(earlier, 0), (later, 0)]


async def test_two_agents_keep_the_same_position_each(histories, database):
    mine, others = await histories.take_over(AGENT), await histories.take_over(OTHER_AGENT)

    await histories.write(AGENT, mine, stated(0, a_statement()), NO_TURNS_KEPT)
    await histories.write(OTHER_AGENT, others, stated(0, a_statement()), NO_TURNS_KEPT)

    assert sorted(kept_record(database, "client_id, untold_seq")) == [(OTHER_AGENT, 0), (AGENT, 0)]


async def test_a_decision_a_write_the_generation_refuses_carried_is_kept_nowhere(histories, database):
    stale = await histories.take_over(AGENT)
    await histories.take_over(AGENT)

    with pytest.raises(StaleGenerationError):
        await histories.write(AGENT, stale, stated(0, a_statement()), NO_TURNS_KEPT)

    assert kept_record(database, "id") == []


async def test_a_decision_is_listed_by_its_kind_beside_the_told_entries_and_is_no_entry_of_his_history(
    histories, database
):
    mine = await histories.take_over(AGENT)
    delta = HistoryDelta(0, (said(1, "told"),), 0, (), 0, kept_first=0, kept=(said(1, "told"),))
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)
    await histories.write(AGENT, mine, stated(0, a_statement()), NO_TURNS_KEPT)

    kept = await histories.kept_records(AGENT)

    assert [(each.kind, each.entries) for each in kept] == [("line", 1), ("turn_state", 1)]
    [(untold,)] = [(entry,) for kind, entry in kept_record(database, "kind, entry") if kind == "turn_state"]
    with pytest.raises(ValueError, match="names no kind"):
        entry_from_stored(untold)

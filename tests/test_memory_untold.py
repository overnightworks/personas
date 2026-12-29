"""The decisions of his that no turn is told, kept in the record of a real Postgres: with no ordinal, under the key of
their owner's generation and position, listed by kind and found by no recall."""

from __future__ import annotations

import json
import secrets
from dataclasses import replace
from datetime import datetime

import pytest
from agents.floor import HoldEnding
from agents.member import PartyKind, SetTurnStateRefusal

from personas.entries import NO_TURNS_KEPT, HistoryDelta, HoldAnswer, Stamp, Unanswered
from personas.failures import StaleGenerationError
from personas.memory import PostgresMemory
from personas.stored import entry_from_stored
from tests.support.fakes import WALL_START
from tests.support.history import TABLE, a_hold_decision, a_lookup, a_statement, said
from tests.support.postgres import PARTY_COLUMNS, kept_record, named_by_id
from tests.support.standings import AGENT, SECOND_AGENT, party
from tests.support.stores import store_over

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

ROW_COLUMNS = (
    *("ordinal", "kind", "app", "place_kind", "place_id", "generation", "own", "speaker"),
    *("owner_generation", "untold_seq"),
)


def stated(first: int, *decisions) -> HistoryDelta:
    """A delta that hands the record the decisions, the first of them at the position ``first``."""
    return HistoryDelta(0, (), 0, untold_first=first, untold=tuple(decisions))


async def test_a_decision_is_kept_without_an_ordinal_as_his_own_in_its_place_under_its_owners_generation(
    histories, database
):
    mine = await histories.take_over(AGENT)
    statement = a_statement()

    await histories.write(AGENT, mine, stated(0, statement), NO_TURNS_KEPT)

    assert kept_record(database, *ROW_COLUMNS) == [
        (None, "turn_state", statement.app, TABLE.kind, TABLE.id, None, True, None, mine, 0)
    ]


async def test_a_decision_is_kept_with_its_arguments_and_the_apps_refusal_or_the_code_of_its_failure(
    histories, database
):
    mine = await histories.take_over(AGENT)
    refused = a_statement(thinking=False, outcome=SetTurnStateRefusal.NOT_HELD)
    failed = a_statement(outcome=Unanswered("network_failure"))

    await histories.write(AGENT, mine, stated(0, refused, failed, a_statement()), NO_TURNS_KEPT)

    rows = sorted(kept_record(database, "untold_seq", "entry"))
    assert [(entry["statement"], entry["outcome"]) for _, entry in rows] == [
        ({"place": {"kind": "table", "id": "table-1"}}, "not_held"),
        ({"place": {"kind": "table", "id": "table-1"}, "thinking": True}, {"code": "network_failure"}),
        ({"place": {"kind": "table", "id": "table-1"}, "thinking": True}, None),
    ]


async def test_decisions_handed_over_again_after_an_unknown_outcome_are_kept_once_and_the_next_ones_after_them(
    histories, database
):
    """TURNS-109."""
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

    assert sorted(kept_record(database, "owner_generation", "untold_seq")) == [(earlier, 0), (later, 0)]


async def test_two_agents_keep_the_same_position_each(histories, database):
    mine, others = await histories.take_over(AGENT), await histories.take_over(SECOND_AGENT)

    await histories.write(AGENT, mine, stated(0, a_statement()), NO_TURNS_KEPT)
    await histories.write(SECOND_AGENT, others, stated(0, a_statement()), NO_TURNS_KEPT)

    assert sorted(kept_record(database, "client_id", "untold_seq")) == [(SECOND_AGENT, 0), (AGENT, 0)]


async def test_a_decision_a_write_the_generation_refuses_carried_is_kept_nowhere(histories, database):
    stale = await histories.take_over(AGENT)
    await histories.take_over(AGENT)
    delta = stated(0, a_statement())

    with pytest.raises(StaleGenerationError):
        await histories.write(AGENT, stale, delta, NO_TURNS_KEPT)

    assert kept_record(database, "id") == []


async def test_a_decision_is_listed_by_its_kind_beside_the_told_entries_and_is_no_entry_of_his_history(
    histories, database
):
    mine = await histories.take_over(AGENT)
    delta = HistoryDelta(0, (), 0, kept_first=0, kept=(said(1, "told"),))
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)
    await histories.write(AGENT, mine, stated(0, a_statement()), NO_TURNS_KEPT)

    kept = await histories.kept_records(AGENT)

    assert [(each.kind, each.entries) for each in kept] == [("line", 1), ("turn_state", 1)]
    [(untold,)] = [(entry,) for kind, entry in kept_record(database, "kind", "entry") if kind == "turn_state"]
    with pytest.raises(ValueError, match="names no kind"):
        entry_from_stored(untold)


async def test_a_hold_decision_and_a_lookup_are_kept_as_his_own_with_no_ordinal_their_stamp_and_their_own_kind(
    histories, database
):
    """TURNS-133, TURNS-136, TURNS-151."""
    mine = await histories.take_over(AGENT)
    him, ada = party(secrets.token_hex(8), PartyKind.AGENT), party(secrets.token_hex(8))
    stamp = Stamp(him, (him, ada), (him, ada), him)
    said_line = a_hold_decision(ending=HoldEnding.SAID_THEN_CONTINUED, line="One moment.", style="calm")
    unanswered = a_hold_decision(ending=HoldEnding.DROPPED, outcome=Unanswered("network_failure"))
    decisions = [
        replace(each, stamp=stamp)
        for each in (said_line, unanswered, a_lookup(hits=(3, 5), person="Anna", since=WALL_START))
    ]

    await histories.write(AGENT, mine, stated(0, *decisions), NO_TURNS_KEPT)

    rows = sorted(kept_record(database, "untold_seq", "kind", "ordinal", "own", *PARTY_COLUMNS, "entry"))
    himself, ada_too = named_by_id(database, (him, ada))
    assert [row[1:8] for row in rows] == [
        ("hold_decision", None, True, himself, [himself, ada_too], [himself, ada_too], himself),
        ("hold_decision", None, True, himself, [himself, ada_too], [himself, ada_too], himself),
        ("lookup", None, True, himself, [himself, ada_too], [himself, ada_too], himself),
    ]
    first, second, lookup = (row[8] for row in rows)
    assert (first["line"], first["style"], first["outcome"]) == ("One moment.", "calm", HoldAnswer.DECIDED.value)
    assert second["outcome"] == {"code": "network_failure"}
    assert (lookup["text"], lookup["hits"], lookup["refusal"]) == ("red fox", [3, 5], None)
    assert (lookup["person"], datetime.fromisoformat(lookup["since"]), lookup["before"]) == ("Anna", WALL_START, None)
    assert not any(each.principal.sub in json.dumps(entry) for entry in (first, second, lookup) for each in (him, ada))
    assert [kept.kind for kept in await histories.kept_records(AGENT)] == ["hold_decision", "lookup"]


@pytest.mark.parametrize(
    ("erase", "left"),
    [
        (lambda memory: memory.erase_agent(AGENT), [(SECOND_AGENT,)]),
        (lambda memory: memory.erase_all(), []),
    ],
    ids=["one agent", "every agent"],
)
async def test_an_erase_removes_the_hold_decisions_and_lookups_with_every_other_row_of_the_agent(
    histories, database, erase, left
):
    """TURNS-138."""
    for client_id in (AGENT, SECOND_AGENT):
        owner = await histories.take_over(client_id)
        await histories.write(client_id, owner, stated(0, a_hold_decision(), a_lookup()), NO_TURNS_KEPT)

    async with store_over(database, PostgresMemory) as memory:
        await erase(memory)

    assert sorted(set(kept_record(database, "client_id"))) == left

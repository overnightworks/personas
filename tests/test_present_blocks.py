"""Which skill blocks his next request appends, and which tools are sent deferred."""

from __future__ import annotations

import pytest

from personas.present import AppOffer, BlockDue, blocks_due, deferred_by_app
from tests.support.history import a_declaration, a_skill_of, a_skill_read, a_tools_load, history_holding
from tests.support.standings import APP

SAY_PLAY = ("say", "play")
SECOND = "https://second.test/mcp"


def an_offer(app: str, skills, *tools: str) -> AppOffer:
    return AppOffer(app, tuple(a_declaration(each) for each in tools), tuple(skills))


GREETING = a_skill_of("greeting", *SAY_PLAY)


FIRST_BLOCK = BlockDue(APP, GREETING, read=True, tools=SAY_PLAY)
SAY_PLAY_OFFERED = (an_offer(APP, (GREETING,), *SAY_PLAY),)
FIRST, SECOND_OF_THE_APP, QUIET = (
    a_skill_of("first", "say", "play"),
    a_skill_of("second", "play", "wave"),
    a_skill_of("quiet"),
)
SAME_NAME_OF_THE_APP, SAME_NAME_OF_THE_SECOND = a_skill_of("greeting", "say"), a_skill_of("greeting", "play")


@pytest.mark.parametrize(
    ("offers", "held", "present", "deferred", "due"),
    [
        pytest.param(
            (an_offer(APP, (GREETING,), *SAY_PLAY, "wave"),),
            (),
            (APP,),
            {APP: (*SAY_PLAY, "wave")},
            [FIRST_BLOCK],
            id="no read and no load: both",
        ),
        pytest.param(
            (an_offer(APP, (GREETING,), *SAY_PLAY, "wave"),),
            (a_skill_read(name=GREETING.name), a_tools_load()),
            (APP,),
            {APP: (*SAY_PLAY, "wave")},
            [],
            id="the read and the load held: none",
        ),
        pytest.param(
            SAY_PLAY_OFFERED,
            (a_skill_read(name=GREETING.name), a_tools_load(tools=("say",))),
            (APP,),
            {APP: SAY_PLAY},
            [BlockDue(APP, GREETING, read=False, tools=("play",))],
            id="a tool no load names yet: the load alone",
        ),
        pytest.param(
            SAY_PLAY_OFFERED,
            (a_tools_load(),),
            (APP,),
            {APP: SAY_PLAY},
            [BlockDue(APP, GREETING, read=True, tools=())],
            id="the read cut and the load held: the read alone",
        ),
        pytest.param(SAY_PLAY_OFFERED, (), (SECOND,), {APP: SAY_PLAY}, [], id="an app he holds no place at: none"),
        pytest.param(
            (an_offer(APP, (GREETING,), "say"),),
            (),
            (APP,),
            {APP: ("say",)},
            [BlockDue(APP, GREETING, read=True, tools=("say",))],
            id="a tool the app does not send deferred is not loaded",
        ),
        pytest.param(
            SAY_PLAY_OFFERED,
            (a_tools_load(app=SECOND),),
            (APP,),
            {APP: SAY_PLAY},
            [FIRST_BLOCK],
            id="a load of another app holds nothing of this one",
        ),
        pytest.param(
            SAY_PLAY_OFFERED,
            (a_skill_read(name=GREETING.name, app=SECOND),),
            (APP,),
            {APP: SAY_PLAY},
            [FIRST_BLOCK],
            id="a read of another app holds nothing of the skill of that name at this one",
        ),
        pytest.param(
            (an_offer(APP, (FIRST, SECOND_OF_THE_APP, QUIET), "say", "play", "wave"),),
            (),
            (APP,),
            {APP: ("say", "play", "wave")},
            [
                BlockDue(APP, FIRST, read=True, tools=("say", "play")),
                BlockDue(APP, SECOND_OF_THE_APP, read=True, tools=("wave",)),
                BlockDue(APP, QUIET, read=True, tools=()),
            ],
            id="a tool two skills name is loaded by the first and a skill naming none is read alone",
        ),
        pytest.param(
            (an_offer(SECOND, (SAME_NAME_OF_THE_SECOND,), "play"), an_offer(APP, (SAME_NAME_OF_THE_APP,), "say")),
            (),
            (APP, SECOND),
            {APP: ("say",), SECOND: ("play",)},
            [
                BlockDue(SECOND, SAME_NAME_OF_THE_SECOND, read=True, tools=("play",)),
                BlockDue(APP, SAME_NAME_OF_THE_APP, read=True, tools=("say",)),
            ],
            id="two apps whose skills share a name each get a block in the order of the offers",
        ),
    ],
)
def test_the_block_due_is_each_present_apps_skill_whose_read_or_deferred_tools_his_history_does_not_hold(
    offers, held, present, deferred, due
):
    assert blocks_due(offers, present, deferred, history_holding(held)) == tuple(due)


def test_only_a_tool_a_skill_of_its_app_names_is_sent_deferred_and_an_app_with_none_has_none():
    offers = (
        an_offer(APP, (a_skill_of("greeting", "play", "wave"),), "say", "play"),
        an_offer(SECOND, (QUIET,), "wave"),
        an_offer("https://none.test/mcp", ()),
        an_offer("https://empty.test/mcp", (GREETING,)),
    )

    assert deferred_by_app(offers) == {APP: ("play",)}

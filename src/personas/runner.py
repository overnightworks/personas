"""The runner: one loop for each agent and app that listens, and one waiter for a moment of his own where his entry
sets a quiet, while this pod owns the agent."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, NoReturn

from personas.due import resumed_silence, resumed_turns, wait_length
from personas.failures import known
from personas.loop import AgentLoop
from personas.mind import Mind
from personas.present import present_of
from personas.recall import swept_before
from personas.task_record import ending_loud_when_cancelled, unrequested_unless_cancelling
from personas.tokens import AgentTokens
from personas.tool_lists import KeptLists
from personas.write_through import WriteThrough

if TYPE_CHECKING:
    from personas.chance import Chance
    from personas.clock import Clock
    from personas.config import AgentCredentials, AppTarget, Config
    from personas.loop import Boundaries
    from personas.ownership import Owned, Ownership


async def _run_loop(loop: AgentLoop, agent_task: asyncio.Task[object]) -> None:
    """Runs a loop; one that ends cancelled while its agent's task is not being cancelled ends the runner loud.

    The agent task's own count says so: it is above zero when the ownership or the runner cancels it and while its
    group aborts after a loop's loud end. A loop task's count is not read, a cancelled lifecycle session lowers it."""
    return await ending_loud_when_cancelled(loop.run(), partial(unrequested_unless_cancelling, agent_task))


def _loops_of(
    agent: AgentCredentials, apps: tuple[AppTarget, ...], boundaries: Boundaries, mind: Mind
) -> list[AgentLoop]:
    """One loop for each app that listens; they share the agent's tokens and the lists kept of his other apps."""
    tokens = AgentTokens(boundaries.tokens, agent, boundaries.clock)
    kept_lists = KeptLists()
    return [AgentLoop(agent, app, boundaries, mind, tokens, apps, kept_lists) for app in apps if app.listens]


async def _passed(clock: Clock, seconds: float, anew: asyncio.Event) -> bool:
    """Whether the seconds passed before ``anew`` was set."""
    ends = (asyncio.create_task(clock.sleep(seconds)), asyncio.create_task(anew.wait()))
    try:
        await asyncio.wait(ends, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for end in ends:
            end.cancel()
    if anew.is_set():
        return False
    ends[0].result()
    return True


async def _wait_for_moments(mind: Mind, quiet_seconds: float, clock: Clock, chance: Chance) -> NoReturn:
    """One wait after another for a moment of his own, while he holds a talking place: whatever starts the wait anew
    ends it early, and one that ran to its end offers him a moment."""
    anew = mind.wait_anew()
    while True:
        anew.clear()
        quiet = mind.thinning_quiet_so_far(clock.now())
        if quiet is None:
            await anew.wait()
        elif await _passed(clock, wait_length(quiet_seconds, quiet, chance.unit()), anew):
            mind.offer_moment(clock.now())


async def run_all(config: Config, boundaries: Boundaries, ownership: Ownership) -> NoReturn:
    """One loop for every app that listens, for each agent while this pod owns it; a loop never ends on its own."""
    agents = {agent.client_id: agent for agent in config.agents}

    async def serve_agent(owned: Owned) -> NoReturn:
        """Every loop of the agent, over the history he was taken over with, which is written through as it grows."""
        agent_task = known(asyncio.current_task(), "an agent is served inside its own task")
        clock = boundaries.clock
        resumed = resumed_turns(owned.history.turns, clock.now(), clock.wall())
        present = present_of(owned.history)
        mind = Mind(
            config.history_bytes,
            config.history_keep_bytes,
            config.budget_pause_cap_seconds,
            present,
            resumed,
            silence=resumed_silence(present.history.entries, clock.now(), clock.wall()),
            keeping_record=boundaries.memory is not None,
        )
        # A kept due place of an app no loop takes turns in would stand in front of every other place for good.
        turn_apps = {app.mcp_url for app in config.apps if app.listens and app.binds_tools}
        mind.undue(lambda at: at.app not in turn_apps)
        if boundaries.memory is not None:
            mind.aged_out(swept_before(clock.wall(), boundaries.memory.keep_days))
        agent = agents[owned.client_id]
        write_through = WriteThrough(mind, owned, boundaries)
        loops = _loops_of(agent, config.apps, boundaries, mind)
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(write_through.run())
                if agent.quiet_seconds is not None:
                    group.create_task(_wait_for_moments(mind, agent.quiet_seconds, clock, boundaries.chance))
                for loop in loops:
                    group.create_task(_run_loop(loop, agent_task))
                try:
                    while True:
                        await asyncio.Event().wait()
                finally:
                    # The agent's cancel lands here before the group cancels his loops and turns, so a turn it cuts
                    # finds his mind stopping.
                    mind.stopping()
                    write_through.stopping(config.ownership.cancel_margin_seconds)
        finally:
            if agent_task.cancelling():
                # The statements have their share of his stop's margin and leave the rest to his last write; the write
                # beside them runs outside their group, so a statement's defect does not cancel his last write.
                flush = asyncio.create_task(write_through.flush_on_stop())
                try:
                    async with asyncio.TaskGroup() as stop:
                        for loop in loops:
                            stop.create_task(loop.state_on_stop(write_through.seconds_left_for_statements()))
                finally:
                    await flush
                    # The statements decided more, which the write beside them could not see.
                    await write_through.flush_on_stop()

    await ownership.serve(list(agents), serve_agent, boundaries.ready.announce)

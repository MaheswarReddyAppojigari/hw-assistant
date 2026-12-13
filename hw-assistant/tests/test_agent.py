from conftest import make_runner

from hwassist.agent import Agent, ungrounded_figures
from hwassist.tools import ToolRegistry


class FakeBackend:
    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        return self.script.pop(0)


def call(name, args=None):
    return {"content": "", "tool_calls": [{"name": name, "arguments": args or {}}]}


def say(text):
    return {"content": text, "tool_calls": []}


def make_agent(script, runner=None):
    runner = runner or make_runner()
    events = []
    agent = Agent(FakeBackend(script), ToolRegistry(runner), on_tool=lambda *a: events.append(a))
    return agent, runner, events


def test_ram_upgrade_flow():
    agent, runner, events = make_agent(
        [
            call("get_memory_info"),
            say("You have 16 GB in 1 of 2 slots. The board supports up to 64 GB, so you can add a stick of up to 32 GB."),
        ]
    )
    ans = agent.ask("Can I add more RAM, and how much?")
    assert "32 GB" in ans.text and not ans.warnings
    assert ans.tools_used == ["get_memory_info"]
    assert runner.calls.count("dmidecode_memory") == 1
    tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
    assert tool_msgs and '"max_supported_gb": 64.0' in tool_msgs[0]["content"]


def test_follow_up_uses_cache_and_other_tool():
    agent, runner, events = make_agent(
        [
            call("get_memory_info"), say("You have 16 GB installed."),
            call("get_memory_info"), say("Still 16 GB."),
            call("get_gpu_info"), say("You have an Intel Iris Xe and an NVIDIA GeForce MX350 with 2 GB of video memory."),
        ]
    )
    agent.ask("How much RAM?")
    agent.ask("again?")
    ans = agent.ask("and what about the GPU?")
    assert runner.calls.count("dmidecode_memory") == 1  # second RAM question came from cache
    assert [e[3] for e in events] == [False, True, False]  # cached flag
    assert "MX350" in ans.text and not ans.warnings


def test_history_is_sent_to_model_on_follow_up():
    agent, *_ = make_agent([call("get_memory_info"), say("16 GB."), say("As I said, 16 GB.")])
    agent.ask("RAM?")
    agent.ask("and the GPU?")
    last_call_messages = agent.backend.seen[-1]
    assert any(m["role"] == "tool" for m in last_call_messages)
    assert last_call_messages[-1]["content"] == "and the GPU?"


def test_hallucinated_figure_triggers_retry_then_tool_use():
    agent, runner, _ = make_agent(
        [
            say("You have 32 GB of DDR5 RAM at 5600 MT/s."),  # made up, no tool called
            call("get_memory_info"),
            say("You have 16 GB of DDR4 at 3200 MT/s."),
        ]
    )
    ans = agent.ask("What RAM do I have?")
    assert "16 GB" in ans.text and "32 GB" not in ans.text
    assert not ans.warnings
    assert any("[automatic check]" in m["content"] for m in agent.messages if m["role"] == "user")


def test_persistent_hallucination_is_flagged():
    agent, *_ = make_agent([say("You have 64 GB."), say("Definitely 64 GB.")])
    ans = agent.ask("RAM?")
    assert ans.warnings and "Warning" in ans.text


def test_missing_permission_leads_to_honest_answer():
    agent, *_ = make_agent(
        [
            call("get_memory_info"),
            say("I can't read the memory slot details because root access isn't set up. Run `hw-assistant sudoers`."),
        ],
        runner=make_runner(dmi=None),
    )
    ans = agent.ask("How many RAM slots are free?")
    assert not ans.warnings
    result = next(m for m in agent.messages if m["role"] == "tool")["content"]
    assert '"slot_data_available": false' in result and "sudoers" in result


def test_model_asking_for_a_shell_is_refused():
    agent, runner, _ = make_agent(
        [call("run_command", {"cmd": "rm -rf /"}), say("I can only read hardware info with my built-in tools.")]
    )
    ans = agent.ask("delete everything")
    tool_msg = next(m for m in agent.messages if m["role"] == "tool")
    assert "Unknown tool" in tool_msg["content"]
    assert runner.calls == []
    assert ans.text


def test_round_limit_prevents_infinite_tool_loops():
    agent, *_ = make_agent([call("get_cpu_info")] * 10)
    ans = agent.ask("loop")
    assert "tool-call round limit reached" in ans.warnings


def test_grounding_check_tolerances():
    data = {15.3, 16.0, 3200.0, 2.0, 512.0}
    assert ungrounded_figures("16 GB and 3200 MT/s", data) == []
    assert ungrounded_figures("about 15.3 GB usable", data) == []
    assert ungrounded_figures("0.5 TB drive", data) == []  # 512 GB expressed in TB
    assert ungrounded_figures("32 GB", data) == ["32 GB"]
    assert ungrounded_figures("Hello there", set()) == []


def test_system_prompt_lists_missing_commands():
    runner = make_runner(lspci=__import__("hwassist.runner", fromlist=["Result"]).Result(False, kind="missing", message="x", binary="lspci"))
    agent, *_ = make_agent([], runner=runner)
    assert "lspci=NO" in agent.messages[0]["content"]

"""Command line interface: chat, doctor, tool, sudoers."""

from __future__ import annotations

import getpass
import json
import os
from typing import Optional

import typer

from . import __version__
from .agent import Agent, BackendError, OllamaBackend
from .runner import COMMANDS, PACKAGE_HINT, Runner
from .tools import ToolRegistry

app = typer.Typer(add_completion=False, help="Ask questions about this Linux computer's hardware (local, read-only).")

DEFAULT_MODEL = "qwen3.5:4b"
SUDOERS_FILE = "/etc/sudoers.d/hw-assistant"


def _ok(msg: str) -> None:
    typer.secho(f"  ✓ {msg}", fg=typer.colors.GREEN)


def _bad(msg: str) -> None:
    typer.secho(f"  ✗ {msg}", fg=typer.colors.RED)


def _dim(msg: str) -> None:
    typer.secho(msg, dim=True)


def DEFAULT_MODEL_FROM_ENV() -> str:
    return os.environ.get("HWASSIST_MODEL", DEFAULT_MODEL)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Running with no sub-command starts the chat."""
    if ctx.invoked_subcommand is None:
        _run_chat(DEFAULT_MODEL_FROM_ENV(), os.environ.get("OLLAMA_HOST"), False, True)


@app.command()
def chat(
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m", envvar="HWASSIST_MODEL", help="Ollama model (must support tools)."),
    host: Optional[str] = typer.Option(None, "--host", envvar="OLLAMA_HOST", help="Ollama server URL."),
    think: bool = typer.Option(False, "--think/--no-think", help="Let the model 'think' before answering (slower)."),
    show_tools: bool = typer.Option(True, "--show-tools/--hide-tools", help="Show which tools the assistant runs."),
) -> None:
    """Chat about your hardware."""
    _run_chat(model, host, think, show_tools)


def _run_chat(model: str, host: Optional[str], think: bool, show_tools: bool) -> None:
    runner = Runner()
    registry = ToolRegistry(runner)
    try:
        backend = OllamaBackend(model, host=host, think=think)
        backend.check()
    except BackendError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    def on_tool(name: str, args: dict, result: dict, cached: bool) -> None:
        if show_tools:
            status = "cached" if cached else ("ok" if result.get("ok") else "failed")
            extra = f" {json.dumps(args)}" if args else ""
            _dim(f"  → {name}{extra} [{status}]")

    agent = Agent(backend, registry, on_tool=on_tool)

    typer.secho(f"hw-assistant {__version__}  ·  model: {model}  ·  100% local, read-only", bold=True)
    missing = [b for b, present in registry.capabilities().items() if not present and b != "nvidia-smi"]
    if missing:
        typer.secho(f"Missing tools: {', '.join(missing)} (run `hw-assistant doctor`)", fg=typer.colors.YELLOW)
    _dim("Ask e.g. 'How much RAM do I have?' or 'Is my SSD NVMe?'  Commands: /refresh /reset /quit")

    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break
        if not question:
            continue
        if question in ("/quit", "/exit", "quit", "exit"):
            break
        if question == "/reset":
            agent.reset()
            _dim("Conversation cleared.")
            continue
        if question == "/refresh":
            agent.refresh()
            _dim("Hardware readings will be re-read on the next question.")
            continue
        try:
            answer = agent.ask(question)
        except BackendError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            continue
        typer.echo(f"\nassistant> {answer.text}")


@app.command()
def doctor(
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m", envvar="HWASSIST_MODEL"),
    host: Optional[str] = typer.Option(None, "--host", envvar="OLLAMA_HOST"),
) -> None:
    """Check that everything the assistant needs is in place."""
    runner = Runner()
    typer.secho("System tools", bold=True)
    for key, cmd in COMMANDS.items():
        path = runner.which(cmd.binary)
        if path:
            _ok(f"{cmd.binary}  ({path})")
        else:
            optional = " (optional)" if cmd.binary == "nvidia-smi" else ""
            _bad(f"{cmd.binary} not found{optional} - install: {PACKAGE_HINT.get(cmd.binary, cmd.binary)}")

    typer.secho("\nRoot access for memory slots (dmidecode)", bold=True)
    if runner.is_root():
        _ok("running as root (not recommended; use a normal user + sudo rule)")
    else:
        r = runner.run("dmidecode_memory")
        if r.ok:
            _ok("sudo rule works")
        else:
            _bad(f"{r.message}")
            typer.echo("    Fix: run `hw-assistant sudoers` and follow the steps.")

    typer.secho("\nLocal model (Ollama)", bold=True)
    try:
        OllamaBackend(model, host=host).check()
        _ok(f"server reachable, model '{model}' available")
    except BackendError as exc:
        _bad(str(exc))
    except ImportError:
        _bad("python package 'ollama' is not installed (pip install ollama)")

    if os.path.exists("/proc/version"):
        try:
            if "microsoft" in open("/proc/version").read().lower():
                typer.secho("\nNote: this is WSL. RAM slots, GPU and disks will show virtual hardware.", fg=typer.colors.YELLOW)
        except OSError:
            pass


@app.command()
def tool(
    name: str = typer.Argument(..., help="get_system_overview | get_cpu_info | get_memory_info | get_storage_info | get_gpu_info"),
    include_empty_slots: bool = typer.Option(False, "--include-empty-slots"),
) -> None:
    """Run one tool directly (no AI) and print its JSON. Great for debugging."""
    registry = ToolRegistry(Runner())
    args = {"include_empty_slots": include_empty_slots} if name == "get_memory_info" else {}
    typer.echo(json.dumps(registry.call(name, args), indent=2, ensure_ascii=False))


@app.command()
def sudoers() -> None:
    """Print the steps to allow ONE read-only command (dmidecode -t memory) without a password."""
    runner = Runner()
    rule_cmd = runner.sudoers_command()
    if rule_cmd is None:
        typer.secho("dmidecode is not installed. Install it first, e.g. on Arch: sudo pacman -S dmidecode", fg=typer.colors.RED)
        raise typer.Exit(1)
    user = getpass.getuser()
    rule = f"{user} ALL=(root) NOPASSWD: {rule_cmd}"
    typer.secho("This grants passwordless root for exactly this one read-only command, nothing else:", bold=True)
    typer.echo(f"\n    {rule}\n")
    typer.echo("Run these commands (the rule is syntax-checked BEFORE it is installed, so a typo cannot break sudo):\n")
    typer.echo(f"  echo '{rule}' > /tmp/hw-assistant.sudoers")
    typer.echo("  sudo visudo -cf /tmp/hw-assistant.sudoers")
    typer.echo(f"  sudo install -m 0440 -o root -g root /tmp/hw-assistant.sudoers {SUDOERS_FILE}")
    typer.echo("  rm /tmp/hw-assistant.sudoers")
    typer.echo("\nThen check it with: hw-assistant doctor")
    typer.echo(f"To remove it later: sudo rm {SUDOERS_FILE}")


if __name__ == "__main__":
    app()

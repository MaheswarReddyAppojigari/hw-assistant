from typer.testing import CliRunner

from hwassist import cli


def test_bare_command_starts_chat_with_plain_values(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_run_chat", lambda *a: seen.setdefault("args", a))
    result = CliRunner().invoke(cli.app, [])
    assert result.exit_code == 0
    model, host, think, show = seen["args"]
    assert isinstance(model, str) and isinstance(think, bool) and show is True
    assert host is None or isinstance(host, str)

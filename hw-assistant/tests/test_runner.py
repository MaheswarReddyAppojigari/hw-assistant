import subprocess

import pytest

from hwassist import runner as runner_mod
from hwassist.runner import Runner


def make(monkeypatch, root=False):
    r = Runner()
    monkeypatch.setattr(r, "which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr(r, "is_root", lambda: root)
    monkeypatch.setattr(runner_mod.os.path, "realpath", lambda p: p)
    return r


def test_unknown_command_is_refused(monkeypatch):
    r = make(monkeypatch)
    res = r.run("rm -rf /")
    assert not res.ok and res.kind == "not_allowed"


def test_semicolon_injection_is_just_an_unknown_key(monkeypatch):
    r = make(monkeypatch)
    assert r.run("dmidecode_memory; rm -rf /").kind == "not_allowed"


def test_files_outside_allowlist_refused():
    r = Runner()
    for path in ("/etc/shadow", "/etc/passwd", "/sys/class/dmi/id/product_serial", "/sys/class/dmi/id/product_uuid", "/proc/meminfo/../version"):
        assert r.read_file(path).kind == "not_allowed", path


def test_sudo_used_only_for_root_command(monkeypatch):
    r = make(monkeypatch)
    argv, err = r.build_argv("dmidecode_memory")
    assert err is None
    assert argv == ["/usr/bin/sudo", "-n", "/usr/bin/dmidecode", "-t", "memory"]
    argv, _ = r.build_argv("lscpu")
    assert argv == ["/usr/bin/lscpu"]  # no sudo for ordinary commands


def test_no_sudo_when_already_root(monkeypatch):
    r = make(monkeypatch, root=True)
    argv, _ = r.build_argv("dmidecode_memory")
    assert argv == ["/usr/bin/dmidecode", "-t", "memory"]


def test_missing_binary(monkeypatch):
    r = make(monkeypatch)
    monkeypatch.setattr(r, "which", lambda b: None)
    res = r.run("lspci")
    assert res.kind == "missing" and res.binary == "lspci"


def test_subprocess_called_without_shell_and_with_safe_env(monkeypatch):
    r = make(monkeypatch)
    seen = {}

    def fake_run(argv, **kw):
        seen.update(argv=argv, **kw)
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(runner_mod.subprocess, "run", fake_run)
    assert r.run("lscpu").ok
    assert seen["shell"] is False
    assert isinstance(seen["argv"], list)
    assert seen["env"]["LC_ALL"] == "C"
    assert seen["timeout"] > 0
    assert seen["stdin"] == subprocess.DEVNULL


@pytest.mark.parametrize("stderr", ["sudo: a password is required", "sudo: sorry, you are not allowed to run sudo", "sudo: a terminal is required to read the password"])
def test_missing_sudo_rule_is_permission_error(monkeypatch, stderr):
    r = make(monkeypatch)
    monkeypatch.setattr(runner_mod.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 1, stdout="", stderr=stderr))
    res = r.run("dmidecode_memory")
    assert res.kind == "permission"


def test_timeout(monkeypatch):
    r = make(monkeypatch)

    def boom(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 10)

    monkeypatch.setattr(runner_mod.subprocess, "run", boom)
    assert r.run("lscpu").kind == "timeout"


def test_sudoers_command_matches_runner_argv(monkeypatch):
    r = make(monkeypatch)
    assert r.sudoers_command() == "/usr/bin/dmidecode -t memory"

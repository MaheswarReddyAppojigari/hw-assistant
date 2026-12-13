from pathlib import Path

import pytest

from hwassist.runner import DMI_DIR, Result, Runner

FIX = Path(__file__).parent / "fixtures"


def fx(name: str) -> str:
    return (FIX / name).read_text()


class FakeRunner(Runner):
    """Replays saved command outputs; never touches the real system."""

    def __init__(self, commands=None, files=None):
        self.commands = commands if commands is not None else {}
        self.files = files if files is not None else {}
        self.calls: list[str] = []

    def which(self, binary):
        return f"/usr/bin/{binary}"

    def available(self, key):
        r = self.commands.get(key)
        return bool(r and r.kind != "missing")

    def run(self, key):
        self.calls.append(key)
        return self.commands.get(key, Result(False, kind="missing", message=f"'{key}' is not installed", binary=key))

    def read_file(self, path):
        if path in self.files:
            return Result(True, self.files[path])
        return Result(False, kind="missing", message=f"{path} does not exist on this system")

    def uname(self):
        return {"kernel": "6.9.1-arch1-1", "machine": "x86_64"}


def make_runner(dmi="dmidecode_memory_laptop.txt", **overrides) -> FakeRunner:
    commands = {
        "lscpu": Result(True, fx("lscpu.txt")),
        "lsblk": Result(True, fx("lsblk.json")),
        "lspci": Result(True, fx("lspci_mm.txt")),
        "nvidia_smi": Result(True, fx("nvidia_smi.csv")),
        "dmidecode_memory": Result(True, fx(dmi)) if dmi else Result(False, kind="permission", message="root access for this read-only command is not set up (no matching sudo rule)", binary="dmidecode"),
    }
    commands.update(overrides)
    files = {
        "/proc/meminfo": fx("meminfo.txt"),
        "/etc/os-release": 'NAME="Arch Linux"\nPRETTY_NAME="Arch Linux"\n',
        "/proc/version": "Linux version 6.9.1-arch1-1",
        DMI_DIR + "sys_vendor": "Dell Inc.\n",
        DMI_DIR + "product_name": "Latitude 5420\n",
        DMI_DIR + "bios_version": "1.20.0\n",
    }
    return FakeRunner(commands, files)


@pytest.fixture
def runner():
    return make_runner()

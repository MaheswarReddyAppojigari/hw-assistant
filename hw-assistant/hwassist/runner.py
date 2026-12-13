"""Safe, read-only access to the machine.

Everything the assistant can ever touch is listed in this file:

* COMMANDS        - a fixed table of commands. Arguments are hard-coded, the
                    model can never add flags or pass its own strings.
* ALLOWED_FILES   - a fixed set of files that may be read (no globbing, no
                    serial numbers / UUIDs).

Commands are executed with ``shell=False`` (no /bin/sh, so ``;``, ``&&`` and
``|`` mean nothing), with a fixed PATH, a timeout, no stdin and a capped
output size.

Root is needed for exactly one command (``dmidecode -t memory``). It runs as
``sudo -n <dmidecode> -t memory`` and works only if the user installed the
narrow sudoers rule printed by ``hw-assistant sudoers``. ``-n`` means sudo
fails immediately instead of waiting for a password.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass

# Fixed search path: we never trust the caller's $PATH (prevents PATH hijacking).
SEARCH_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
SAFE_ENV = {"PATH": SEARCH_PATH, "LC_ALL": "C", "LANG": "C"}  # C locale = stable output
MAX_OUTPUT_CHARS = 1_000_000
DEFAULT_TIMEOUT = 10.0


@dataclass(frozen=True)
class Command:
    binary: str
    args: tuple[str, ...] = ()
    needs_root: bool = False


COMMANDS: dict[str, Command] = {
    "lscpu": Command("lscpu"),
    "lsblk": Command("lsblk", ("-J", "-b", "-d", "-o", "NAME,SIZE,TYPE,ROTA,TRAN,MODEL,RM")),
    "lspci": Command("lspci", ("-mm",)),
    "dmidecode_memory": Command("dmidecode", ("-t", "memory"), needs_root=True),
    "nvidia_smi": Command(
        "nvidia-smi",
        ("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"),
    ),
}

DMI_DIR = "/sys/class/dmi/id/"
# Deliberately NO product_serial / product_uuid / board_serial: private, and not needed.
DMI_FILES = (
    "sys_vendor",
    "product_name",
    "product_version",
    "board_vendor",
    "board_name",
    "bios_vendor",
    "bios_version",
    "bios_date",
    "chassis_type",
)
ALLOWED_FILES = frozenset(
    {"/proc/meminfo", "/proc/version", "/etc/os-release"}
    | {DMI_DIR + name for name in DMI_FILES}
)

# Which package provides which binary (used for friendly hints).
PACKAGE_HINT = {
    "lscpu": "util-linux",
    "lsblk": "util-linux",
    "lspci": "pciutils",
    "dmidecode": "dmidecode",
    "nvidia-smi": "NVIDIA driver utilities (optional, only for NVIDIA GPUs)",
    "sudo": "sudo",
}


@dataclass
class Result:
    ok: bool
    stdout: str = ""
    kind: str = "ok"  # ok | missing | permission | timeout | failed | not_allowed
    message: str = ""
    binary: str = ""


class Runner:
    """The only object that touches the operating system."""

    # ---- discovery -------------------------------------------------------
    def which(self, binary: str) -> str | None:
        return shutil.which(binary, path=SEARCH_PATH)

    def available(self, key: str) -> bool:
        cmd = COMMANDS.get(key)
        return bool(cmd and self.which(cmd.binary))

    def is_root(self) -> bool:
        return os.geteuid() == 0

    def sudoers_command(self) -> str | None:
        """The exact command string the sudoers rule must allow."""
        cmd = COMMANDS["dmidecode_memory"]
        path = self.which(cmd.binary)
        if not path:
            return None
        return " ".join([os.path.realpath(path), *cmd.args])

    # ---- commands --------------------------------------------------------
    def build_argv(self, key: str) -> tuple[list[str] | None, Result | None]:
        cmd = COMMANDS.get(key)
        if cmd is None:
            return None, Result(False, kind="not_allowed", message=f"'{key}' is not an allow-listed command")
        path = self.which(cmd.binary)
        if path is None:
            return None, Result(False, kind="missing", message=f"'{cmd.binary}' is not installed", binary=cmd.binary)
        if cmd.needs_root and not self.is_root():
            sudo = self.which("sudo")
            if sudo is None:
                return None, Result(False, kind="missing", message="'sudo' is not installed", binary="sudo")
            # realpath so the path matches the sudoers rule exactly (/usr/sbin -> /usr/bin on Arch)
            return [sudo, "-n", os.path.realpath(path), *cmd.args], None
        return [path, *cmd.args], None

    def run(self, key: str) -> Result:
        argv, err = self.build_argv(key)
        if err is not None:
            return err
        cmd = COMMANDS[key]
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=DEFAULT_TIMEOUT,
                env=SAFE_ENV,
                stdin=subprocess.DEVNULL,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Result(False, kind="timeout", message=f"'{cmd.binary}' timed out after {DEFAULT_TIMEOUT:.0f}s")
        except OSError as exc:
            return Result(False, kind="failed", message=f"could not run '{cmd.binary}': {exc}")

        if proc.returncode != 0:
            return self._classify_failure(cmd, proc.stderr or "")
        return Result(True, stdout=proc.stdout[:MAX_OUTPUT_CHARS])

    @staticmethod
    def _classify_failure(cmd: Command, stderr: str) -> Result:
        low = stderr.lower()
        sudo_markers = ("password is required", "not allowed", "may not run sudo", "not in the sudoers", "a terminal is required")
        if cmd.needs_root and any(m in low for m in sudo_markers):
            return Result(
                False,
                kind="permission",
                message="root access for this read-only command is not set up (no matching sudo rule)",
                binary=cmd.binary,
            )
        if "permission denied" in low or "operation not permitted" in low:
            return Result(False, kind="permission", message=f"permission denied running '{cmd.binary}'", binary=cmd.binary)
        snippet = " ".join(stderr.split())[:200]
        return Result(False, kind="failed", message=f"'{cmd.binary}' failed: {snippet or 'non-zero exit status'}", binary=cmd.binary)

    # ---- files -----------------------------------------------------------
    def read_file(self, path: str) -> Result:
        if path not in ALLOWED_FILES:
            return Result(False, kind="not_allowed", message=f"reading '{path}' is not allowed")
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return Result(True, stdout=fh.read(262_144))
        except FileNotFoundError:
            return Result(False, kind="missing", message=f"{path} does not exist on this system")
        except PermissionError:
            return Result(False, kind="permission", message=f"permission denied reading {path}")
        except OSError as exc:
            return Result(False, kind="failed", message=f"could not read {path}: {exc}")

    # ---- misc ------------------------------------------------------------
    def uname(self) -> dict[str, str]:
        u = platform.uname()
        return {"kernel": u.release, "machine": u.machine}

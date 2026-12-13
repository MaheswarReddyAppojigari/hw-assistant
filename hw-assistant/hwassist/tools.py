"""The tools the model may call.

Each tool gathers facts through the Runner, parses them into structured data and
returns a small dict. The model never sees raw command output and never chooses
a command, only a tool name plus arguments that are validated against a schema.

Every result has `ok`. On failure it carries `error`, `reason` and a `hint` so the
assistant can say *why* it cannot answer instead of guessing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from . import parsers
from .runner import COMMANDS, DMI_DIR, DMI_FILES, PACKAGE_HINT, Result, Runner

STANDARD_MODULE_GB = (2, 4, 8, 16, 32, 64, 128)


def _failure(r: Result, what: str) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "error": f"{what}: {r.message}", "reason": r.kind}
    if r.kind == "missing" and r.binary:
        out["hint"] = f"Install the package that provides '{r.binary}': {PACKAGE_HINT.get(r.binary, r.binary)}."
    elif r.kind == "permission":
        out["hint"] = "Run `hw-assistant sudoers` and follow the steps to allow this one read-only command."
    return out


def _virtual_hint(vendor: str | None, product: str | None, proc_version: str | None) -> str | None:
    if proc_version and "microsoft" in proc_version.lower():
        return "This is Linux running inside WSL, so values describe a virtual machine, not the physical laptop."
    text = f"{vendor or ''} {product or ''}".lower()
    for marker in ("vmware", "virtualbox", "qemu", "kvm", "virtual machine", "xen", "innotek", "bochs"):
        if marker in text:
            return "This looks like a virtual machine, so values describe virtual hardware, not a physical laptop."
    return None


# ------------------------------------------------------------------ overview
def get_system_overview(runner: Runner) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for name in DMI_FILES:
        r = runner.read_file(DMI_DIR + name)
        if r.ok and r.stdout.strip():
            info[name] = r.stdout.strip()

    osr = runner.read_file("/etc/os-release")
    pv = runner.read_file("/proc/version")
    out: dict[str, Any] = {"ok": True, "notes": []}
    out.update(
        {
            "manufacturer": info.get("sys_vendor"),
            "model": info.get("product_name"),
            "model_version": info.get("product_version"),
            "board": " ".join(x for x in (info.get("board_vendor"), info.get("board_name")) if x) or None,
            "bios_version": info.get("bios_version"),
            "bios_date": info.get("bios_date"),
            "os": parsers.parse_os_release(osr.stdout) if osr.ok else None,
            **runner.uname(),
        }
    )
    hint = _virtual_hint(info.get("sys_vendor"), info.get("product_name"), pv.stdout if pv.ok else None)
    if hint:
        out["notes"].append(hint)
    if not info:
        out["notes"].append("The firmware (DMI) did not expose manufacturer/model information on this system.")
    return {k: v for k, v in out.items() if v not in (None, "", [])} | {"ok": True}


# ----------------------------------------------------------------------- cpu
def get_cpu_info(runner: Runner) -> dict[str, Any]:
    r = runner.run("lscpu")
    if not r.ok:
        return _failure(r, "CPU information unavailable")
    cpu = parsers.parse_lscpu(r.stdout)
    out: dict[str, Any] = {"ok": True, "source": "lscpu", **cpu}
    if cpu.get("hypervisor"):
        out["notes"] = ["Running under a hypervisor, so CPU counts may be virtual."]
    return out


# -------------------------------------------------------------------- memory
def _upgrade_summary(max_gb: float, installed_gb: float, free_slots: int, modules: list[dict[str, Any]]) -> dict[str, Any]:
    headroom = round(max_gb - installed_gb, 2)
    out: dict[str, Any] = {
        "max_supported_gb": max_gb,
        "installed_gb": installed_gb,
        "headroom_gb": max(headroom, 0),
        "free_slots": free_slots,
    }
    soldered = bool(modules) and all(m.get("looks_soldered") for m in modules if m.get("state") == "installed")
    if soldered:
        out["likely_soldered"] = True
        out["can_add_memory"] = False
        return out
    if headroom <= 0:
        out["can_add_memory"] = False
    elif free_slots > 0:
        per_slot = headroom / free_slots
        fits = [s for s in STANDARD_MODULE_GB if s <= per_slot + 1e-9]
        out["can_add_memory"] = True
        out["largest_standard_module_per_free_slot_gb"] = max(fits) if fits else None
    else:
        out["can_add_memory"] = False
        out["note"] = "All slots are used; more memory would mean replacing existing modules with larger ones."
    return out


def get_memory_info(runner: Runner, include_empty_slots: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": True, "notes": [], "sources": []}

    mi = runner.read_file("/proc/meminfo")
    if mi.ok:
        out.update(parsers.parse_meminfo(mi.stdout))
        out["sources"].append("/proc/meminfo")

    r = runner.run("dmidecode_memory")
    dmi = parsers.parse_dmi_memory(r.stdout) if r.ok else None
    if r.ok and dmi is None:
        out["slot_data_available"] = False
        out["notes"].append(
            "The firmware did not expose memory slot data (common in virtual machines and WSL). "
            "Slot count, free slots and maximum supported memory cannot be determined."
        )
    elif not r.ok:
        out["slot_data_available"] = False
        fail = _failure(r, "Memory slot details unavailable")
        out["slot_error"] = fail["error"]
        if "hint" in fail:
            out["hint"] = fail["hint"]
        out["notes"].append(
            "Without dmidecode the slot count, free slots and maximum supported memory cannot be determined."
        )
        if not mi.ok:
            return _failure(mi, "Memory information unavailable") | {"slot_error": fail["error"]}
    else:
        out["slot_data_available"] = True
        out["sources"].append("dmidecode -t memory")
        out["installed_total_gb"] = dmi["installed_gb"]
        out["slots"] = {"total": dmi["total_slots"], "used": dmi["used_slots"], "free": dmi["free_slots"]}
        if dmi["unknown_slots"]:
            out["slots"]["unknown_state"] = dmi["unknown_slots"]
        out["max_supported_gb"] = dmi["max_capacity_gb"]
        devices = dmi["devices"]
        shown = devices if include_empty_slots else [d for d in devices if d["state"] == "installed"]
        out["modules"] = [{k: v for k, v in d.items() if k != "looks_soldered"} for d in shown]

        if dmi["max_capacity_gb"]:
            out["upgrade"] = _upgrade_summary(dmi["max_capacity_gb"], dmi["installed_gb"], dmi["free_slots"], devices)
            if out["upgrade"].get("likely_soldered"):
                out["notes"].append("The memory looks soldered to the board (LPDDR / chips), so it probably cannot be upgraded.")
        else:
            out["notes"].append("The firmware did not report a maximum supported capacity.")
        out["notes"].append(
            "Maximum capacity is reported by the laptop firmware and is sometimes inaccurate; "
            "check the manufacturer's specifications before buying memory."
        )
        usable = out.get("usable_total_gb")
        if usable and dmi["installed_gb"] and abs(dmi["installed_gb"] - usable) / dmi["installed_gb"] > 0.03:
            out["notes"].append("Usable RAM is a little below installed RAM because the firmware/GPU reserve some.")

    if not out["sources"]:
        return {"ok": False, "error": "No memory information could be read.", "reason": "failed"}
    return out


# ------------------------------------------------------------------- storage
def get_storage_info(runner: Runner) -> dict[str, Any]:
    r = runner.run("lsblk")
    if not r.ok:
        return _failure(r, "Storage information unavailable")
    try:
        disks = parsers.parse_lsblk(r.stdout)
    except (ValueError, TypeError) as exc:
        return {"ok": False, "error": f"Could not parse lsblk output: {exc}", "reason": "failed"}
    out: dict[str, Any] = {"ok": True, "source": "lsblk", "disks": disks, "disk_count": len(disks)}
    if not disks:
        out["notes"] = ["No physical disks were listed (virtual machines/containers sometimes hide them)."]
    return out


# ----------------------------------------------------------------------- gpu
def get_gpu_info(runner: Runner) -> dict[str, Any]:
    pci = runner.run("lspci")
    smi = runner.run("nvidia_smi")
    if not pci.ok and not smi.ok:
        return _failure(pci, "GPU information unavailable")

    out: dict[str, Any] = {"ok": True, "sources": [], "notes": []}
    if pci.ok:
        out["gpus"] = parsers.parse_lspci_gpus(pci.stdout)
        out["sources"].append("lspci")
        if not out["gpus"]:
            out["notes"].append("lspci listed no display controller (virtual machines/WSL often expose none).")
    else:
        out["notes"].append(f"lspci unavailable ({pci.message}); GPU list may be incomplete.")
    if smi.ok:
        nv = parsers.parse_nvidia_smi(smi.stdout)
        if nv:
            out["nvidia"] = nv
            out["sources"].append("nvidia-smi")
    return out


# ------------------------------------------------------------------ registry
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    properties: dict[str, dict[str, Any]]
    func: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": self.properties, "required": []},
            },
        }


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "get_system_overview",
        "Laptop manufacturer and model, BIOS version, operating system and kernel. "
        "Also says if this is a virtual machine or WSL.",
        {},
        get_system_overview,
    ),
    ToolSpec(
        "get_cpu_info",
        "Processor model, cores, threads, architecture, clock speeds and cache sizes.",
        {},
        get_cpu_info,
    ),
    ToolSpec(
        "get_memory_info",
        "RAM: installed and usable size, memory slots (total/used/free), module type and speed, "
        "maximum supported capacity and an upgrade summary. Use for any RAM or memory upgrade question.",
        {
            "include_empty_slots": {
                "type": "boolean",
                "description": "Also list empty slots in the module list.",
            }
        },
        get_memory_info,
    ),
    ToolSpec(
        "get_storage_info",
        "Physical disks: model, size, and whether each is NVMe SSD, SATA SSD or HDD.",
        {},
        get_storage_info,
    ),
    ToolSpec(
        "get_gpu_info",
        "Graphics adapters (integrated and dedicated) and NVIDIA video memory and driver if available.",
        {},
        get_gpu_info,
    ),
)


def _coerce(spec: dict[str, Any], value: Any) -> tuple[Any, str | None]:
    if spec.get("type") == "boolean":
        if isinstance(value, bool):
            return value, None
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true", None
        return None, "must be true or false"
    return None, "unsupported parameter type"


class ToolRegistry:
    def __init__(self, runner: Runner):
        self.runner = runner
        self._by_name = {t.name: t for t in TOOLS}

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in TOOLS]

    def names(self) -> list[str]:
        return list(self._by_name)

    def capabilities(self) -> dict[str, bool]:
        caps = {COMMANDS[k].binary: self.runner.available(k) for k in COMMANDS}
        return caps

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        spec = self._by_name.get(name)
        if spec is None:
            return {
                "ok": False,
                "error": f"Unknown tool '{name}'. There is no such tool and commands cannot be run directly.",
                "available_tools": self.names(),
            }
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                return {"ok": False, "error": "Tool arguments must be a JSON object."}
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "Tool arguments must be a JSON object."}

        clean: dict[str, Any] = {}
        for key, value in arguments.items():
            if key not in spec.properties:
                continue  # unknown arguments are ignored; they can never reach a command
            coerced, err = _coerce(spec.properties[key], value)
            if err:
                return {"ok": False, "error": f"Invalid argument '{key}': {err}."}
            clean[key] = coerced
        try:
            return spec.func(self.runner, **clean)
        except Exception as exc:  # a tool bug must not kill the chat
            return {"ok": False, "error": f"Tool '{name}' crashed: {type(exc).__name__}: {exc}"}

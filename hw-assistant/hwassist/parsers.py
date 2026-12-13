"""Turn raw command output into small, validated dictionaries.

Pure functions only (text in, data out) so they are easy to test with saved
outputs from different machines.
"""

from __future__ import annotations

import json
import re
from typing import Any

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(kB|KB|MB|GB|TB)\b")
_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def parse_size_gb(text: str | None) -> float | None:
    """'16 GB' / '8192 MB' / '4194304 kB' -> GB (binary). None if not a size."""
    if not text:
        return None
    m = _SIZE_RE.match(text)
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2)
    factor = {"kB": 1 / 1024 / 1024, "KB": 1 / 1024 / 1024, "MB": 1 / 1024, "GB": 1.0, "TB": 1024.0}[unit]
    return round(value * factor, 2)


def _int(s: str | None) -> int | None:
    if s is None:
        return None
    m = _NUM_RE.search(s)
    return int(float(m.group(1))) if m else None


def _float(s: str | None) -> float | None:
    if s is None:
        return None
    m = _NUM_RE.search(s)
    return float(m.group(1)) if m else None


def _compact(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v not in (None, "")}


# --------------------------------------------------------------------- lscpu
def parse_lscpu(text: str) -> dict[str, Any]:
    raw: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        raw.setdefault(key.strip(), val.strip())  # first occurrence wins

    sockets = _int(raw.get("Socket(s)"))
    cores_per_socket = _int(raw.get("Core(s) per socket"))
    physical = sockets * cores_per_socket if sockets and cores_per_socket else None
    return _compact(
        {
            "model_name": raw.get("Model name"),
            "vendor": raw.get("Vendor ID"),
            "architecture": raw.get("Architecture"),
            "logical_cpus": _int(raw.get("CPU(s)")),
            "physical_cores": physical,
            "sockets": sockets,
            "threads_per_core": _int(raw.get("Thread(s) per core")),
            "max_mhz": _float(raw.get("CPU max MHz")),
            "min_mhz": _float(raw.get("CPU min MHz")),
            "l2_cache": raw.get("L2 cache"),
            "l3_cache": raw.get("L3 cache"),
            "virtualization_support": raw.get("Virtualization"),
            "hypervisor": raw.get("Hypervisor vendor"),
        }
    )


# --------------------------------------------------------------------- lsblk
def _truthy(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    return str(v).strip().lower() in ("1", "true", "yes")


def _human_bytes(n: int) -> str:
    if n >= 10**12:
        return f"{n / 10**12:.2f} TB"
    return f"{n / 10**9:.0f} GB"


def parse_lsblk(text: str) -> list[dict[str, Any]]:
    data = json.loads(text)
    disks: list[dict[str, Any]] = []
    for dev in data.get("blockdevices", []):
        name = str(dev.get("name", ""))
        if dev.get("type") != "disk" or name.startswith(("zram", "ram", "loop")):
            continue
        try:
            size = int(dev.get("size"))
        except (TypeError, ValueError):
            size = None
        tran = (dev.get("tran") or "").lower() or None
        rota = _truthy(dev.get("rota"))
        is_nvme = name.startswith("nvme") or tran == "nvme"
        if is_nvme:
            kind = "NVMe SSD"
        elif rota is True:
            kind = "HDD (spinning disk)"
        elif rota is False:
            kind = "SSD"
        else:
            kind = "unknown"
        disks.append(
            _compact(
                {
                    "name": name,
                    "model": (dev.get("model") or "").strip() or None,
                    "size_bytes": size,
                    "size": _human_bytes(size) if size else None,
                    "kind": kind,
                    "is_nvme": is_nvme,
                    "interface": "NVMe" if is_nvme else (tran.upper() if tran else None),
                    "removable": _truthy(dev.get("rm")),
                }
            )
        )
    return disks


# --------------------------------------------------------------------- lspci
_GPU_CLASSES = ("vga compatible controller", "3d controller", "display controller")


def parse_lspci_gpus(text: str) -> list[dict[str, str]]:
    gpus = []
    for line in text.splitlines():
        quoted = re.findall(r'"([^"]*)"', line)
        if len(quoted) < 3 or not line.strip():
            continue
        cls, vendor, device = quoted[0], quoted[1], quoted[2]
        if cls.lower() in _GPU_CLASSES:
            gpus.append({"pci_slot": line.split()[0], "class": cls, "vendor": vendor, "name": device})
    return gpus


def parse_nvidia_smi(text: str) -> list[dict[str, Any]]:
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        mib = _float(parts[1])
        out.append(
            _compact(
                {
                    "name": parts[0],
                    "vram_gb": round(mib / 1024, 1) if mib else None,
                    "driver_version": parts[2],
                }
            )
        )
    return out


# ------------------------------------------------------------------ meminfo
def parse_meminfo(text: str) -> dict[str, float]:
    kb: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"^(\w+):\s+(\d+)\s*kB", line)
        if m:
            kb[m.group(1)] = float(m.group(2))

    def gb(key: str) -> float | None:
        return round(kb[key] / 1024 / 1024, 2) if key in kb else None

    return _compact(
        {
            "usable_total_gb": gb("MemTotal"),
            "available_gb": gb("MemAvailable"),
            "swap_total_gb": gb("SwapTotal"),
        }
    )


# ---------------------------------------------------------------- os-release
def parse_os_release(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


# ----------------------------------------------------------------- dmidecode
def _dmi_blocks(text: str) -> list[list[str]]:
    blocks, current = [], []
    for line in text.splitlines():
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _dmi_fields(block: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in block:
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        fields.setdefault(key.strip(), val.strip())  # exact per-line key match
    return fields


def _speed(s: str | None) -> int | None:
    if not s:
        return None
    m = re.match(r"^\s*(\d+)\s*(MT/s|MHz)", s)
    return int(m.group(1)) if m else None


def _clean(s: str | None) -> str | None:
    if s is None:
        return None
    if s.strip().lower() in ("unknown", "not specified", "none", "", "[empty]", "undefined"):
        return None
    return s.strip()


def parse_dmi_memory(text: str) -> dict[str, Any] | None:
    """Parse `dmidecode -t memory`. Returns None when the firmware exposed no slot data."""
    arrays: list[dict[str, Any]] = []
    devices: list[dict[str, Any]] = []

    for block in _dmi_blocks(text):
        titles = {ln.strip() for ln in block}
        fields = _dmi_fields(block)
        if "Physical Memory Array" in titles:
            use = fields.get("Use")
            if use not in (None, "System Memory"):
                continue
            arrays.append(
                {
                    "max_capacity_gb": parse_size_gb(fields.get("Maximum Capacity")),
                    "number_of_devices": _int(fields.get("Number Of Devices")),
                }
            )
        elif "Memory Device" in titles:
            size_text = fields.get("Size", "")
            if size_text.lower().startswith("no module"):
                state, size_gb = "empty", None
            else:
                size_gb = parse_size_gb(size_text)
                state = "installed" if size_gb else "unknown"
            form = _clean(fields.get("Form Factor"))
            mtype = _clean(fields.get("Type"))
            soldered = bool(
                (form and form.lower() in ("row of chips", "chip", "die"))
                or (mtype and mtype.upper().startswith("LPDDR"))
            )
            devices.append(
                _compact(
                    {
                        "slot": _clean(fields.get("Locator")),
                        "state": state,
                        "size_gb": size_gb,
                        "type": mtype,
                        "speed_mt_s": _speed(fields.get("Configured Memory Speed"))
                        or _speed(fields.get("Configured Clock Speed"))
                        or _speed(fields.get("Speed")),
                        "form_factor": form,
                        "manufacturer": _clean(fields.get("Manufacturer")),
                        "part_number": _clean(fields.get("Part Number")),
                        "looks_soldered": soldered if state == "installed" else None,
                    }
                )
            )

    if not devices:
        return None

    max_values = [a["max_capacity_gb"] for a in arrays if a["max_capacity_gb"]]
    installed = [d for d in devices if d["state"] == "installed"]
    return {
        "arrays": arrays,
        "devices": devices,
        "total_slots": len(devices),
        "used_slots": len(installed),
        "free_slots": sum(1 for d in devices if d["state"] == "empty"),
        "unknown_slots": sum(1 for d in devices if d["state"] == "unknown"),
        "installed_gb": round(sum(d["size_gb"] for d in installed), 2),
        "max_capacity_gb": round(sum(max_values), 2) if max_values else None,
    }

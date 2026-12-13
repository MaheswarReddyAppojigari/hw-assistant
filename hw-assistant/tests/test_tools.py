from conftest import fx, make_runner

from hwassist.runner import Result
from hwassist.tools import ToolRegistry, get_gpu_info, get_memory_info, get_storage_info


def test_memory_upgrade_example_from_the_brief():
    r = get_memory_info(make_runner())
    assert r["ok"] and r["slot_data_available"]
    assert r["installed_total_gb"] == 16
    assert r["slots"] == {"total": 2, "used": 1, "free": 1}
    assert r["max_supported_gb"] == 64
    up = r["upgrade"]
    assert up["headroom_gb"] == 48
    assert up["can_add_memory"] is True
    assert up["largest_standard_module_per_free_slot_gb"] == 32  # "add a stick of up to 32 GB"
    assert [m["slot"] for m in r["modules"]] == ["DIMM A"]  # empty slots hidden by default


def test_memory_include_empty_slots():
    r = get_memory_info(make_runner(), include_empty_slots=True)
    assert [m["slot"] for m in r["modules"]] == ["DIMM A", "DIMM B"]


def test_memory_without_root_says_unknown_not_guess():
    r = get_memory_info(make_runner(dmi=None))
    assert r["ok"] is True  # /proc/meminfo still works
    assert r["slot_data_available"] is False
    assert "slots" not in r and "max_supported_gb" not in r and "upgrade" not in r
    assert "sudoers" in r["hint"]
    assert r["usable_total_gb"] == 15.3


def test_memory_soldered_is_not_upgradable():
    r = get_memory_info(make_runner(dmi="dmidecode_memory_soldered.txt"))
    assert r["upgrade"]["can_add_memory"] is False and r["upgrade"]["likely_soldered"] is True


def test_memory_no_firmware_data_wsl():
    r = get_memory_info(make_runner(dmidecode_memory=Result(True, "# No SMBIOS nor DMI entry point found, sorry.\n")))
    assert r["slot_data_available"] is False
    assert any("virtual machines" in n for n in r["notes"])


def test_memory_all_slots_full():
    r = get_memory_info(make_runner(dmi="dmidecode_memory_soldered.txt"))
    assert r["slots"]["free"] == 0


def test_storage_nvme_question():
    r = get_storage_info(make_runner())
    assert r["ok"] and any(d["kind"] == "NVMe SSD" for d in r["disks"])


def test_storage_missing_tool_gives_install_hint():
    r = get_storage_info(make_runner(lsblk=Result(False, kind="missing", message="'lsblk' is not installed", binary="lsblk")))
    assert r["ok"] is False and "util-linux" in r["hint"]


def test_gpu_combines_lspci_and_nvidia_smi():
    r = get_gpu_info(make_runner())
    assert len(r["gpus"]) == 2
    assert r["nvidia"][0]["vram_gb"] == 2.0


def test_gpu_works_without_nvidia_smi():
    r = get_gpu_info(make_runner(nvidia_smi=Result(False, kind="missing", message="x", binary="nvidia-smi")))
    assert r["ok"] and "nvidia" not in r


def test_gpu_nothing_available():
    r = get_gpu_info(make_runner(lspci=Result(False, kind="missing", message="'lspci' is not installed", binary="lspci"), nvidia_smi=Result(False, kind="missing", message="x", binary="nvidia-smi")))
    assert r["ok"] is False and "pciutils" in r["hint"]


def test_registry_rejects_unknown_tools_and_never_runs_commands():
    runner = make_runner()
    reg = ToolRegistry(runner)
    for bad in ("run_command", "bash", "dmidecode; rm -rf /", "get_memory_info; ls"):
        out = reg.call(bad, {"cmd": "rm -rf /"})
        assert out["ok"] is False and "Unknown tool" in out["error"]
    assert runner.calls == []


def test_registry_validates_arguments():
    reg = ToolRegistry(make_runner())
    assert reg.call("get_memory_info", {"include_empty_slots": "banana"})["ok"] is False
    assert reg.call("get_memory_info", '{"include_empty_slots": "true"}')["ok"] is True
    assert reg.call("get_cpu_info", {"command": "rm -rf /"})["ok"] is True  # extra args ignored
    assert reg.call("get_cpu_info", "not json")["ok"] is False


def test_system_overview_flags_wsl():
    runner = make_runner()
    runner.files["/proc/version"] = "Linux version 5.15.0-microsoft-standard-WSL2"
    out = ToolRegistry(runner).call("get_system_overview", {})
    assert out["model"] == "Latitude 5420"
    assert any("WSL" in n for n in out["notes"])

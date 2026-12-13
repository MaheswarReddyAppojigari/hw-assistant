from conftest import fx

from hwassist import parsers


def test_parse_size_units():
    assert parsers.parse_size_gb("16 GB") == 16
    assert parsers.parse_size_gb("8192 MB") == 8
    assert parsers.parse_size_gb("4194304 kB") == 4
    assert parsers.parse_size_gb("No Module Installed") is None
    assert parsers.parse_size_gb("Unknown") is None


def test_lscpu():
    cpu = parsers.parse_lscpu(fx("lscpu.txt"))
    assert cpu["model_name"].startswith("11th Gen Intel")
    assert cpu["logical_cpus"] == 8
    assert cpu["physical_cores"] == 4
    assert cpu["threads_per_core"] == 2
    assert cpu["max_mhz"] == 4200.0
    assert "hypervisor" not in cpu


def test_lsblk_classifies_disks_and_skips_zram():
    disks = {d["name"]: d for d in parsers.parse_lsblk(fx("lsblk.json"))}
    assert set(disks) == {"nvme0n1", "sda"}
    assert disks["nvme0n1"]["is_nvme"] is True
    assert disks["nvme0n1"]["kind"] == "NVMe SSD"
    assert disks["nvme0n1"]["size"] == "512 GB"
    assert disks["sda"]["kind"] == "HDD (spinning disk)"
    assert disks["sda"]["interface"] == "SATA"


def test_lsblk_old_style_string_booleans():
    text = '{"blockdevices":[{"name":"sdb","size":"256060514304","type":"disk","rota":"0","tran":"sata","model":"X","rm":"0"}]}'
    (d,) = parsers.parse_lsblk(text)
    assert d["kind"] == "SSD" and d["is_nvme"] is False


def test_lspci_only_gpu_classes():
    gpus = parsers.parse_lspci_gpus(fx("lspci_mm.txt"))
    assert [g["name"] for g in gpus] == ["TigerLake-LP GT2 [Iris Xe Graphics]", "GP108M [GeForce MX350]"]
    assert gpus[1]["vendor"] == "NVIDIA Corporation"


def test_nvidia_smi():
    (g,) = parsers.parse_nvidia_smi(fx("nvidia_smi.csv"))
    assert g["name"] == "NVIDIA GeForce MX350" and g["vram_gb"] == 2.0 and g["driver_version"] == "550.54.14"


def test_meminfo():
    m = parsers.parse_meminfo(fx("meminfo.txt"))
    assert m["usable_total_gb"] == 15.3
    assert "available_gb" in m


def test_dmi_memory_laptop():
    d = parsers.parse_dmi_memory(fx("dmidecode_memory_laptop.txt"))
    assert (d["total_slots"], d["used_slots"], d["free_slots"]) == (2, 1, 1)
    assert d["installed_gb"] == 16
    assert d["max_capacity_gb"] == 64
    stick = d["devices"][0]
    assert stick["type"] == "DDR4" and stick["speed_mt_s"] == 3200 and stick["form_factor"] == "SODIMM"
    assert "serial" not in " ".join(stick).lower()  # privacy: serial numbers are never collected
    assert d["devices"][1]["state"] == "empty"


def test_dmi_memory_ignores_unrelated_size_lines():
    # The reference blueprint used re.findall(r"Size:") which also matches e.g. "Cache Size:".
    text = fx("dmidecode_memory_laptop.txt") + "\nHandle 0x1000, DMI type 7, 27 bytes\nCache Information\n\tInstalled Size: 8 MB\n\tMaximum Size: 8 MB\n\n"
    d = parsers.parse_dmi_memory(text)
    assert d["total_slots"] == 2 and d["installed_gb"] == 16


def test_dmi_memory_soldered():
    d = parsers.parse_dmi_memory(fx("dmidecode_memory_soldered.txt"))
    assert d["installed_gb"] == 16 and d["free_slots"] == 0
    assert all(dev["looks_soldered"] for dev in d["devices"])


def test_dmi_memory_no_data():
    assert parsers.parse_dmi_memory("# dmidecode 3.6\n# No SMBIOS nor DMI entry point found, sorry.\n") is None

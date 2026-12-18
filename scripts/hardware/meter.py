"""Linux/x86-64 PMU windows. All uncore, Xe and NPU values are system wide."""
import ctypes
import json
import os
from pathlib import Path
import platform
import resource
import struct
import subprocess
import threading
import time

import psutil

PMU = Path("/sys/bus/event_source/devices")
FREQ = Path("/sys/class/drm/card1/device/tile0/gt0/freq0")
NPU = Path("/sys/class/accel/accel0/device")
CLOCK = time.perf_counter_ns


def number(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def dump(file, **fields):
    print(json.dumps(fields, allow_nan=False, default=str), file=file, flush=True)


def delta(a, b):
    if a is not None and b is not None and b >= a:
        return b - a


def event(path, name, **fields):
    """Encode named PMU events using this kernel's format, failing closed."""
    spec = (path / "events" / name).read_text().strip()
    for item in spec.split(","):
        key, value = item.split("=")
        fields[key] = int(value, 0)
    cfg = 0
    for key, value in fields.items():
        register, bits = (path / "format" / key).read_text().strip().split(":")
        lo, hi = map(int, bits.split("-"))
        if register != "config" or not 0 <= value < (2 << (hi - lo)):
            raise ValueError("unsupported PMU format")
        cfg |= value << lo
    if platform.machine() != "x86_64":
        raise OSError("perf syscall only supported on x86-64")
    attr = ctypes.create_string_buffer(128)
    struct.pack_into("IIQ", attr, 0, int((path / "type").read_text()), 128, cfg)
    libc = ctypes.CDLL(None, use_errno=True)
    cpu = int((path / "cpumask").read_text().split(",")[0].split("-")[0])
    fd = libc.syscall(298, ctypes.byref(attr), -1, cpu, -1, 8)  # CLOEXEC
    if fd < 0:
        raise OSError(os.strerror(ctypes.get_errno()))
    return fd


class Meter:
    def __init__(self):
        self.proc = psutil.Process()
        self.fd, self.errors, self.scales = {}, {}, {}
        def add(key, path, name, **fields):
            try:
                if key.startswith("imc"):
                    prefix = path / "events" / name
                    if Path(str(prefix) + ".unit").read_text().strip() != "MiB":
                        raise ValueError("unknown IMC unit")
                    self.scales[key] = float(Path(str(prefix) + ".scale").read_text()) * 2**20
                self.fd[key] = event(path, name, **fields)
            except (OSError, ValueError) as e:
                self.errors[key] = str(e)
        self.controllers = sorted(PMU.glob("uncore_imc_free_running_*"))
        for i, path in enumerate(self.controllers):
            for kind in ("read", "write", "total"):
                add(f"imc{i}_{kind}", path, "data_" + kind)
        xe = next(PMU.glob("xe_*"), PMU / "xe")
        for kind in ("active", "total"):
            add(kind, xe, f"engine-{kind}-ticks", engine_class=4, engine_instance=0)
        add("c6_ms", xe, "gt-c6-residency")
        self.samples = []
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        while not self.stop_flag.wait(.02):
            self.samples.append([CLOCK(), number(FREQ / "act_freq"), number(FREQ / "throttle/status"),
                                 number(NPU / "npu_current_frequency_mhz"), self.proc.memory_info().rss])

    def close(self):
        self.stop_flag.set()
        self.thread.join()
        for fd in self.fd.values():
            os.close(fd)

    def snapshot(self):
        pm = {}
        for key, fd in self.fd.items():
            try:
                pm[key] = struct.unpack("Q", os.read(fd, 8))[0]
            except (OSError, struct.error):
                pm[key] = None
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return dict(pm=pm, npu=number(NPU / "npu_busy_time_us"), cpu=time.process_time_ns(),
                    switches=ru.ru_nvcsw + ru.ru_nivcsw, ns=CLOCK())

    def end(self, start):
        stop = self.snapshot()
        elapsed = stop["ns"] - start["ns"]
        counters = {k: delta(val, stop["pm"][k]) for k, val in start["pm"].items()}
        rows = [s for s in reversed(self.samples) if start["ns"] <= s[0] <= stop["ns"]]
        result = dict(start_ns=start["ns"], window_ms=elapsed / 1e6,
                      cpu_cores=(stop["cpu"] - start["cpu"]) / elapsed,
                      context_switches=stop["switches"] - start["switches"], pmu=counters,
                      npu_busy_us=delta(start["npu"], stop["npu"]), samples=rows[::-1])
        for kind in ("read", "write", "total"):
            keys = [f"imc{i}_{kind}" for i in range(len(self.controllers))]
            if keys and all(counters.get(k) is not None for k in keys):
                result[kind + "_bytes"] = sum(counters[k] * self.scales[k] for k in keys)
        if counters.get("total") and counters.get("active") is not None:
            result["ccs_busy_pct"] = 100 * counters["active"] / counters["total"]
        if "read_bytes" in result and "write_bytes" in result:
            result["dram_gbs"] = (result["read_bytes"] + result["write_bytes"]) / elapsed
        return result


def inventory():
    import openvino as ov
    core = ov.Core()
    info = {}
    for device in core.available_devices:
        props = {}
        for k in ("FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "GPU_EXECUTION_UNITS_COUNT",
                  "OPTIMIZATION_CAPABILITIES", "DEVICE_GOPS", "SUPPORTED_PROPERTIES"):
            if k in core.get_property(device, "SUPPORTED_PROPERTIES"):
                v = core.get_property(device, k)
                props[k] = {str(key): value for key, value in v.items()} if isinstance(v, dict) else v
        info[device] = props
    for cmd in ["uname -r", "lscpu", "clinfo -l", "perf --version",
                "dpkg-query -W intel-opencl-icd intel-level-zero-npu libze-intel-gpu1",
                "udevadm info -q property /sys/devices/virtual/dmi/id",
                "perf stat -a -e power/energy-pkg/ sleep 1"]:
        out = subprocess.run(cmd.split(), capture_output=True, text=True)
        text = out.stdout + out.stderr
        if cmd.startswith("udev"):
            text = "\n".join(s for s in text.splitlines() if s.startswith("MEMORY_DEVICE_")
                             and any(f"_{k}=" in s for k in ("DATA_WIDTH", "SIZE", "TYPE",
                                                             "CONFIGURED_SPEED_MTS", "LOCATOR")))
        info[cmd] = text.strip()
    m = Meter()
    info.update(version=ov.__version__, pmu_errors=m.errors, scales=m.scales,
                max_mhz=number(FREQ / "rp0_freq"), npu_max=number(NPU / "npu_max_frequency_mhz"),
                perf_paranoid=number(Path("/proc/sys/kernel/perf_event_paranoid")),
                xe_paranoid=number(Path("/proc/sys/dev/xe/observation_paranoid")))
    m.close()
    return info


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))

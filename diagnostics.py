"""Keep only structured runtime evidence. Never copy arbitrary child output."""
import platform
import re
import subprocess
import time


def hardware():
    lines = [f"Windows {platform.version()} {platform.machine()}"]
    try:
        data = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_VideoController | ForEach-Object "
             "{ Write-Output ($_.Name + ' / driver ' + $_.DriverVersion) }"],
            capture_output=True, timeout=12, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines.extend(data.stdout.decode(errors="replace").strip().splitlines())
    except (OSError, subprocess.SubprocessError):
        lines.append("Windows adapter query unavailable")
    return lines


class Report:
    def __init__(self, mode, notify=None):
        self.notify = notify
        self.start = time.monotonic()
        self.lines = ["Subtitle Generator · XXL r245.4 · Large-v3", f"Mode: {mode}", *hardware()]

    def add(self, message):
        self.lines.append(f"{time.monotonic()-self.start:.1f}s  {message}")

        if self.notify:
            self.notify(self.text())

    def text(self):
        return "\n".join(self.lines)


def evidence(log, trace):
    calls = 0
    if trace.exists():
        with trace.open("rb") as stream:
            calls = sum(bool(re.search(rb"rocblas_\w*gemm", line.lower())) for line in stream)
    errors = set()
    fallback = False
    log.seek(0)
    for line in log:
        if re.search(rb"fall(?:ing)? back to cpu|device[:= ]+cpu|running on:? cpu|on device cpu:\d+", line, re.I):
            fallback = True
        for token in re.findall(rb"\b(?:hipError\w+|rocblas_status_\w+|gfx[0-9a-f]{3,4}|"
                                rb"WinError \d+|[\w]+Error|[\w-]+\.dll)\b", line):
            if len(token) < 64 and len(errors) < 20:
                errors.add(token.decode("ascii"))
    return calls, fallback, sorted(errors)


def hip_probe(directory, output):
    """Runs in a disposable child process so a driver fault cannot crash Qt."""
    import ctypes as ct
    import os
    def record(line):
        with output.open("a", encoding="utf-8") as stream:
            print(line, file=stream)
    try:
        with os.add_dll_directory(str(directory)):
            hip = ct.WinDLL(str(directory / "amdhip64_7.dll"))
            count = ct.c_int()
            rc = hip.hipGetDeviceCount(ct.byref(count))
            record(f"HIP device count={count.value}, status={rc}")
            if rc or count.value < 1:
                return 1
            name = ct.create_string_buffer(256)
            rc = hip.hipDeviceGetName(name, len(name), 0)
            record(f"HIP device 0={name.value.decode(errors='replace')}, status={rc}")
            free, total = ct.c_size_t(), ct.c_size_t()
            rc = hip.hipMemGetInfo(ct.byref(free), ct.byref(total))
            record(f"HIP memory free/total MiB={free.value >> 20}/{total.value >> 20}, status={rc}")
            for dll in ("hipblas.dll", "ctranslate2.dll"):
                record("Loading " + dll)
                ct.WinDLL(str(directory / dll))
            record("HIP runtime loaded")
            return 0
    except OSError as exc:
        record(f"DLL load error {exc.winerror}")
        return 2


def probe(exe, report):
    import os
    import sys
    import tempfile
    from pathlib import Path
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command.append(str(Path(__file__).with_name("app.py")))
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "status.txt"
        try:
            result = subprocess.run([*command, "--hip-probe", exe.parent / "_xxl_data/ctranslate2", output],
                                    timeout=45, creationflags=subprocess.CREATE_NO_WINDOW,
                                    env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"})
        finally:
            if output.is_file():
                report.add(output.read_text(encoding="utf-8").strip())
        report.add(f"HIP probe exit=0x{result.returncode & 0xffffffff:08X}")
        if result.returncode:
            raise RuntimeError("HIP device or library check failed")



def setup_failure(exc):
    import traceback
    from pathlib import Path
    frames = traceback.extract_tb(exc.__traceback__)
    location = " > ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames[-5:])
    detail = f"{type(exc).__name__} at {location}"
    if isinstance(exc, (ValueError, RuntimeError, TimeoutError, ConnectionError)) and not isinstance(exc, UnicodeError):
        message = re.sub(r"(?i)https?://\S+|[a-z]:[\\/].*|\\\\.*", "[redacted]", str(exc))
        detail += " · " + message[:260]
    for attr in ("errno", "code", "returncode"):
        if isinstance(getattr(exc, attr, None), int):
            detail += f" · {attr}={getattr(exc, attr)}"
    if getattr(exc, "winerror", None):
        detail += f" · Windows error {exc.winerror}"
    return detail


class Silent:
    def add(self, message):
        pass


def gpu_loaded(log):
    """CT2 logs placement only after loading. ROCm uses the cuda device enum."""
    log.seek(0)
    return any(re.search(rb"Loaded model .+ on device (?:cuda|hip):\d+\b", line, re.I)
               for line in log)


def cpu_seconds(proc):
    """Coarse cumulative work indicator for long jobs without log output."""
    import ctypes as ct
    import os
    if os.name != "nt" or not isinstance(proc.pid, int):
        return 0
    kernel = ct.windll.kernel32
    kernel.OpenProcess.restype = ct.c_void_p
    handle = kernel.OpenProcess(0x1000, False, proc.pid)
    if not handle:
        return 0
    try:
        values = [ct.c_ulonglong() for _ in range(4)]
        if kernel.GetProcessTimes(ct.c_void_p(handle), *(ct.byref(v) for v in values)):
            return (values[2].value + values[3].value) // 10000000
        return 0
    finally:
        kernel.CloseHandle(ct.c_void_p(handle))


class DeviceMemory:
    """Read one process's Windows GPU allocations, without per-operation tracing."""
    def __init__(self, pid, directory, enabled=True):
        self.pid = pid
        self.path = directory / "device-memory.txt"
        self.enabled = enabled
        self.proc = None

    def __enter__(self):
        import os
        if self.enabled and os.name == "nt" and isinstance(self.pid, int):
            script = r"""
            $ErrorActionPreference='Stop'
            while (Get-Process -Id WORKER_ID -ErrorAction SilentlyContinue) {
                $rows=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
                    Where-Object { $_.Name -like 'pid_WORKER_ID_*' }
                $bytes=0
                foreach ($r in $rows) { $bytes += [int64]$r.DedicatedUsage + [int64]$r.SharedUsage }
                [Console]::WriteLine($bytes)
                [Console]::Out.Flush()
                Start-Sleep -Milliseconds 1200
            }
            """.replace("WORKER_ID", str(self.pid))
            try:
                with self.path.open("wb") as out:
                    self.proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive",
                                                  "-Command", script], stdout=out, stderr=subprocess.DEVNULL,
                                                 creationflags=subprocess.CREATE_NO_WINDOW)
            except OSError:
                pass
        return self

    def peak_mib(self):
        if self.proc is None:
            return 0
        try:
            values = self.path.read_bytes().splitlines()
            return max((int(line) for line in values if line.isdigit()), default=0) // 1048576
        except OSError:
            return 0

    def __exit__(self, *args):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()


def xxl_device(log):
    log.seek(0)
    for line in log:
        match = re.search(rb"Faster-Whisper-XXL[^\r\n]*running on:\s*(.*)", line, re.I)
        if match:
            banner = match[1].lower()
            if b"cpu" in banner:
                return "CPU"
            if re.search(rb"\b(cuda|gpu|hip|amd|radeon)\b", banner):
                return "GPU"
    return "unknown"

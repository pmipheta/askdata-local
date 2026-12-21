"""Docker-isolated code execution for AskData Local."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class SandboxUnavailable(RuntimeError):
    """The isolated sandbox daemon/image is not available."""


class DockerCodeSandbox:
    """Run model-written Python only inside a locked-down Docker container.

    No raw subprocess/exec fallback is permitted. If Docker or the sandbox image
    is missing, callers must report the code route as unavailable.
    """

    def __init__(self, docker_bin: str | None = None, image: str = "askdata-sandbox:py312",
                 timeout_s: float = 10.0, output_limit: int = 65_536, memory_mb: int = 512,
                 cpus: float = 1.0, pids_limit: int = 64):
        self.docker_bin = docker_bin or self._find_docker()
        self.image = image
        self.timeout_s = timeout_s
        self.output_limit = output_limit
        self.memory_mb = memory_mb
        self.cpus = cpus
        self.pids_limit = pids_limit

    @staticmethod
    def _find_docker() -> str:
        found = shutil.which("docker")
        if found:
            return found
        candidates = [
            Path.home() / "AppData/Local/Programs/DockerDesktop/resources/bin/docker.exe",
            Path("C:/Program Files/Docker/Docker/resources/bin/docker.exe"),
        ]
        return str(next((path for path in candidates if path.exists()), "docker"))

    def _run_docker(self, args: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess:
        return subprocess.run([self.docker_bin, *args], capture_output=True, text=True, timeout=timeout, check=False)

    def daemon_ok(self) -> bool:
        try:
            result = self._run_docker(["info", "--format", "{{.ServerVersion}}"], timeout=5)
            return result.returncode == 0 and bool(result.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            return False

    def image_ok(self) -> bool:
        try:
            result = self._run_docker(["image", "inspect", self.image], timeout=5)
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def available(self) -> bool:
        return self.daemon_ok() and self.image_ok()

    def health(self) -> dict[str, Any]:
        daemon, image = self.daemon_ok(), self.image_ok()
        return {"available": daemon and image, "daemon": daemon, "image": image, "image_name": self.image}

    @staticmethod
    def _read_limited(stream, limit: int, sink: list[bytes]) -> None:
        collected = bytearray()
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if len(collected) < limit:
                collected.extend(chunk[: max(0, limit - len(collected))])
        sink.append(bytes(collected))

    @staticmethod
    def _parse_stdout(stdout: str) -> dict[str, Any] | None:
        candidates = [line.strip() for line in stdout.splitlines() if line.strip()]
        for candidate in reversed(candidates):
            try:
                value = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        try:
            value = json.loads(stdout)
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def _remove_container(self, name: str) -> bool:
        """Force-remove a container and verify it is gone; retry briefly."""
        for _ in range(3):
            try:
                self._run_docker(["rm", "-f", name], timeout=5)
                check = self._run_docker(["container", "inspect", name], timeout=5)
                if check.returncode != 0:
                    return True
            except (OSError, subprocess.SubprocessError):
                continue
        return False

    def run(self, code: str, csv_data: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        if not isinstance(code, str) or not code.strip():
            raise SandboxUnavailable("No code was provided to the sandbox.")
        if not self.available():
            raise SandboxUnavailable(
                "Docker sandbox is unavailable. Start Docker Desktop and build the sandbox image "
                "(docker build -t askdata-sandbox:py312 docker/sandbox)."
            )
        timeout = float(timeout_s or self.timeout_s)
        host_dir = Path(tempfile.mkdtemp(prefix="askdata_sandbox_"))
        # Docker bind mounts preserve host permissions on Linux; the container runs as UID 65534.
        os.chmod(host_dir, 0o755)
        container_name = "askdata-sbx-" + uuid.uuid4().hex[:12]
        cleanup_ok = True
        started = time.perf_counter()
        try:
            (host_dir / "data.csv").write_text(csv_data, encoding="utf-8")
            (host_dir / "program.py").write_text(code, encoding="utf-8")
            os.chmod(host_dir / "data.csv", 0o644)
            os.chmod(host_dir / "program.py", 0o644)
            docker_args = [
                "run", "--rm", "--name", container_name, "--pull", "never",
                "--network", "none", "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--memory", f"{self.memory_mb}m", "--memory-swap", f"{self.memory_mb}m",
                "--cpus", str(self.cpus), "--pids-limit", str(self.pids_limit),
                "--user", "65534:65534", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges:true",
                "--workdir", "/tmp",
                "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTHONUNBUFFERED=1",
                "--env", "ASKDATA_INPUT=/sandbox/data.csv", "--env", "HOME=/tmp",
                "--mount", f"type=bind,source={host_dir},target=/sandbox,readonly",
                self.image, "python", "-I", "/sandbox/program.py",
            ]
            proc = subprocess.Popen([self.docker_bin, *docker_args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out_parts: list[bytes] = []
            err_parts: list[bytes] = []
            readers = [
                threading.Thread(target=self._read_limited, args=(proc.stdout, self.output_limit, out_parts), daemon=True),
                threading.Thread(target=self._read_limited, args=(proc.stderr, self.output_limit, err_parts), daemon=True),
            ]
            for reader in readers:
                reader.start()
            timed_out = False
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                cleanup_ok = self._remove_container(container_name)
                if not cleanup_ok and proc.poll() is None:
                    proc.kill()
            for reader in readers:
                reader.join(timeout=1)
            if proc.poll() is None:
                proc.kill()
            stdout = out_parts[0].decode("utf-8", errors="replace") if out_parts else ""
            stderr = err_parts[0].decode("utf-8", errors="replace") if err_parts else ""
            parsed = self._parse_stdout(stdout) if proc.returncode == 0 and not timed_out else None
            return {
                "ok": bool(proc.returncode == 0 and not timed_out and parsed is not None and cleanup_ok),
                "cleanup_ok": cleanup_ok,
                "exit_code": proc.returncode,
                "timed_out": timed_out,
                "stdout": stdout,
                "stderr": stderr,
                "parsed": parsed,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "container": container_name,
                "image": self.image,
                "limits": {"timeout_s": timeout, "memory_mb": self.memory_mb, "cpus": self.cpus, "pids_limit": self.pids_limit, "output_limit": self.output_limit},
            }
        except FileNotFoundError as exc:
            raise SandboxUnavailable("Docker executable was not found.") from exc
        finally:
            shutil.rmtree(host_dir, ignore_errors=True)

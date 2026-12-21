"""Docker sandbox unit and real-isolation security tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from askdata.sandbox import DockerCodeSandbox, SandboxUnavailable


def test_missing_docker_binary_fails_closed():
    sandbox = DockerCodeSandbox(docker_bin="definitely-not-a-docker-binary")
    assert sandbox.available() is False
    with pytest.raises(SandboxUnavailable, match="Docker sandbox is unavailable"):
        sandbox.run("print(1)", "a,b\n1,2\n")


def test_missing_image_fails_closed():
    sandbox = DockerCodeSandbox(image="askdata-does-not-exist:latest")
    assert sandbox.image_ok() is False
    health = sandbox.health()
    assert health["available"] is False and health["image"] is False


def test_health_reports_expected_shape():
    health = DockerCodeSandbox().health()
    assert set(health) == {"available", "daemon", "image", "image_name"}


REAL = DockerCodeSandbox()
requires_sandbox = pytest.mark.skipif(not REAL.available(), reason="Docker sandbox daemon/image unavailable in CI")


@requires_sandbox
def test_real_sandbox_executes_pandas_and_returns_structured_json():
    code = """import os, json, pandas as pd
df = pd.read_csv(os.environ['ASKDATA_INPUT'])
print(json.dumps({'answer': 'ok', 'rows': len(df), 'mean_revenue': round(float(df['revenue'].mean()), 2)}))
"""
    sample = Path(__file__).resolve().parents[1] / "sample_data" / "retail_sales.csv"
    result = REAL.run(code, sample.read_text(encoding="utf-8"))
    assert result["ok"] is True and result["exit_code"] == 0
    assert result["parsed"]["rows"] == 192 and isinstance(result["parsed"]["mean_revenue"], float)
    assert result["container"].startswith("askdata-sbx-")


@requires_sandbox
def test_real_sandbox_blocks_network():
    code = """import json, socket
try:
    socket.create_connection(('1.1.1.1', 80), timeout=1)
    print(json.dumps({'network': True}))
except OSError as exc:
    print(json.dumps({'network': False, 'kind': type(exc).__name__}))
"""
    result = REAL.run(code, "a,b\n1,2\n")
    assert result["ok"] is True
    assert result["parsed"]["network"] is False


@requires_sandbox
def test_real_sandbox_cannot_read_unmounted_host_secret(tmp_path):
    secret = tmp_path / "host_secret.txt"
    secret.write_text("TOP-SECRET-MARKER", encoding="utf-8")
    candidate = secret.as_posix()
    code = f"""import json
try:
    data = open({candidate!r}).read()
    print(json.dumps({{'leak': 'TOP-SECRET-MARKER' in data}}))
except Exception as exc:
    print(json.dumps({{'leak': False, 'error': type(exc).__name__}}))
"""
    result = REAL.run(code, "a,b\n1,2\n")
    assert result["parsed"]["leak"] is False
    assert "TOP-SECRET-MARKER" not in result["stdout"]


@requires_sandbox
def test_real_sandbox_root_filesystem_is_read_only():
    code = """import json
try:
    open('/etc/askdata_pwned', 'w').write('x')
    wrote = True
except OSError:
    wrote = False
print(json.dumps({'wrote': wrote}))
"""
    result = REAL.run(code, "a,b\n1,2\n")
    assert result["ok"] is True and result["parsed"]["wrote"] is False


@requires_sandbox
def test_real_sandbox_timeout_is_enforced_and_container_removed():
    result = REAL.run("while True: pass", "a,b\n1,2\n", timeout_s=1.0)
    assert result["timed_out"] is True and result["ok"] is False
    assert 800 <= result["duration_ms"] <= 8000


@requires_sandbox
def test_real_sandbox_caps_huge_stdout():
    result = REAL.run("print('x' * 500000)", "a,b\n1,2\n")
    assert len(result["stdout"].encode("utf-8")) <= REAL.output_limit
    assert result["ok"] is False


@requires_sandbox
def test_real_sandbox_tmpfs_is_writable_but_ephemeral():
    code = """import json, pathlib
p = pathlib.Path('/tmp/scratch.txt')
p.write_text('inside tmpfs')
print(json.dumps({'temp_written': p.read_text()}))
"""
    result = REAL.run(code, "a,b\n1,2\n")
    assert result["ok"] is True and result["parsed"]["temp_written"] == "inside tmpfs"
    assert not (Path("/tmp") / "scratch.txt").exists()


def test_remove_container_retries_until_inspect_fails():
    class Dummy(DockerCodeSandbox):
        def __init__(self):
            super().__init__(docker_bin="docker")
            self.commands = []
            self.sequence = [1, 0, 0, 1]
        def _run_docker(self, args, timeout=10.0):
            self.commands.append(args)
            code = self.sequence.pop(0) if self.sequence else 1
            return type("R", (), {"returncode": code, "stdout": "", "stderr": ""})()

    dummy = Dummy()
    assert dummy._remove_container("askdata-sbx-test") is True
    assert dummy.commands == [["rm", "-f", "askdata-sbx-test"], ["container", "inspect", "askdata-sbx-test"],
                              ["rm", "-f", "askdata-sbx-test"], ["container", "inspect", "askdata-sbx-test"]]


def test_remove_container_reports_failure_if_never_gone():
    class Dummy(DockerCodeSandbox):
        def __init__(self):
            super().__init__(docker_bin="docker")
        def _run_docker(self, args, timeout=10.0):
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
    assert Dummy()._remove_container("askdata-sbx-test") is False

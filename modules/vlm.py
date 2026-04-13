"""vLLM server lifecycle and OpenAI client helpers."""

import atexit
import base64
import json
import os
import signal
import socket
import sys
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 8000
DEFAULT_SERVER_READY_TIMEOUT = 900

VLM_MODEL_VARIANTS = {
    "bf16": {"model_id": "Qwen/Qwen3.5-27B",     "gpu_mem_util": "0.85"},
    "fp8":  {"model_id": "Qwen/Qwen3.5-27B-FP8", "gpu_mem_util": "0.50"},
}

_server_proc: subprocess.Popen | None = None
_active_managed: bool = False


def detect_gpu_backend() -> str:
    """Auto-detect whether the current host exposes NVIDIA, ROCm, or CPU only."""
    import shutil

    if any(Path("/dev").glob("nvidia*")) or shutil.which("nvidia-smi"):
        return "nvidia"
    if Path("/dev/kfd").exists():
        return "rocm"
    return "cpu"


def _resolve_vllm_bin() -> str:
    local = PROJECT_ROOT / ".venv" / "bin" / "vllm"
    if local.exists():
        try:
            shebang = local.read_text().splitlines()[0].strip()
        except OSError:
            shebang = ""
        if not shebang.startswith("#!") or Path(shebang[2:]).exists():
            return str(local)
    return ""


def _resolve_vllm_cmd() -> list[str]:
    launcher = _resolve_vllm_bin()
    if launcher:
        return [launcher]

    # Fall back to the installed module entrypoint if the console script points
    # at a missing interpreter, which can happen after moving/rebuilding venvs.
    return [sys.executable, "-m", "vllm.entrypoints.cli.main"]


def _models_url(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1") + "/v1/models"


def _format_model_ids(model_ids: list[str]) -> str:
    return ", ".join(model_ids) if model_ids else "<none>"


def _is_local_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def _fetch_served_model_ids(base_url: str) -> list[str]:
    with urlopen(_models_url(base_url), timeout=5) as resp:
        if resp.status != 200:
            raise URLError(f"Unexpected status code: {resp.status}")
        payload = json.load(resp)

    data = payload.get("data")
    if not isinstance(data, list):
        return []

    model_ids: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or "").strip()
        if model_id:
            model_ids.append(model_id)
    return model_ids


def _validate_served_model(base_url: str, expected_model_id: str) -> str:
    model_ids = _fetch_served_model_ids(base_url)
    if expected_model_id not in model_ids:
        raise RuntimeError(
            f"Expected model '{expected_model_id}' at {_models_url(base_url)}, "
            f"but observed: {_format_model_ids(model_ids)}"
        )
    print(
        f"Using vLLM model {expected_model_id} from {_models_url(base_url)} "
        f"(available: {_format_model_ids(model_ids)})"
    )
    return expected_model_id


def start_vllm_server(
    port: int,
    cuda_devices: str,
    model_variant: str = "bf16",
    gpu_memory_utilization: float | None = None,
) -> subprocess.Popen:
    global _server_proc
    variant = VLM_MODEL_VARIANTS[model_variant]
    model_id = variant["model_id"]

    if _is_local_port_in_use(port):
        raise RuntimeError(
            f"Port {port} is already in use on localhost. "
            "Stop the existing service, choose a different --vlm-port, "
            "or pass --vlm-base-url explicitly."
        )

    # Resolution order: explicit param > env var > variant default
    if gpu_memory_utilization is not None:
        gpu_mem = str(gpu_memory_utilization)
    else:
        gpu_mem = os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", variant["gpu_mem_util"])

    tp_size = len([d for d in cuda_devices.split(",") if d.strip()])
    cmd = [
        *_resolve_vllm_cmd(), "serve", model_id,
        "--port", str(port),
        "--tensor-parallel-size", str(tp_size),
        "--max-model-len", "32768",
        "--reasoning-parser", "qwen3",
        "--enable-prefix-caching",
        "--gpu_memory_utilization", gpu_mem,
    ]
    backend = detect_gpu_backend()
    if backend == "rocm":
        cmd += ["--dtype", "auto"]
    elif model_variant == "bf16":
        # Qwen3.5 bf16 on NVIDIA is more stable with eager mode.
        cmd += ["--dtype", "bfloat16", "--enforce-eager"]

    env = {**os.environ}
    if backend == "rocm":
        env["HIP_VISIBLE_DEVICES"] = cuda_devices
        env["ROCR_VISIBLE_DEVICES"] = cuda_devices
        env.setdefault("VLLM_USE_V1", "0")
    else:
        env["CUDA_VISIBLE_DEVICES"] = cuda_devices

    _server_proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        start_new_session=True,
    )
    atexit.register(stop_vllm_server)
    device_label = "ROCm" if backend == "rocm" else "CUDA"
    print(
        f"Started vLLM server "
        f"(pid={_server_proc.pid}, port={port}, model={model_id}, {device_label}={cuda_devices})"
    )
    return _server_proc


def wait_for_server(
    base_url: str,
    expected_model_id: str | None = None,
    timeout: int = DEFAULT_SERVER_READY_TIMEOUT,
    interval: float = 5.0,
) -> list[str]:
    timeout = int(os.environ.get("VLLM_STARTUP_TIMEOUT", timeout))
    models_url = _models_url(base_url)
    deadline = time.monotonic() + timeout
    last_seen_model_ids: list[str] = []
    while time.monotonic() < deadline:
        if _server_proc is not None and _server_proc.poll() is not None:
            stderr = _server_proc.stderr.read().decode(errors="replace") if _server_proc.stderr else ""
            details = ""
            if last_seen_model_ids:
                details = (
                    f"\nLast responsive models at {models_url}: "
                    f"{_format_model_ids(last_seen_model_ids)}"
                )
            raise RuntimeError(
                f"vLLM server died (rc={_server_proc.returncode}):\n"
                f"{stderr[-2000:]}{details}"
            )
        try:
            model_ids = _fetch_served_model_ids(base_url)
            if model_ids:
                last_seen_model_ids = model_ids
                if expected_model_id is None or expected_model_id in model_ids:
                    print(f"vLLM server ready: {_format_model_ids(model_ids)}")
                    return model_ids
        except (URLError, OSError, json.JSONDecodeError, ValueError):
            pass
        time.sleep(interval)
    details = ""
    if expected_model_id is not None:
        details = f" Expected model: {expected_model_id}."
    if last_seen_model_ids:
        details += f" Last responsive models: {_format_model_ids(last_seen_model_ids)}."
    raise TimeoutError(f"vLLM server not ready after {timeout}s at {models_url}.{details}")


def stop_vllm_server() -> None:
    global _server_proc
    if _server_proc is None or _server_proc.poll() is not None:
        _server_proc = None
        return
    pgid = None
    try:
        pgid = os.getpgid(_server_proc.pid)
    except OSError:
        pass
    print(f"Stopping vLLM server (pid={_server_proc.pid})...")
    if pgid is not None and pgid != os.getpgrp():
        os.killpg(pgid, signal.SIGTERM)
    else:
        _server_proc.terminate()
    try:
        _server_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if pgid is not None and pgid != os.getpgrp():
            os.killpg(pgid, signal.SIGKILL)
        else:
            _server_proc.kill()
        _server_proc.wait()
    _server_proc = None


def make_client(base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key="EMPTY")


def ensure_vllm_running(
    port: int = DEFAULT_PORT,
    cuda_devices: str = "0,1",
    base_url: str | None = None,
    model_variant: str = "bf16",
    gpu_memory_utilization: float | None = None,
) -> tuple[OpenAI, str]:
    """Return an OpenAI-compatible client and validated model id."""
    global _active_managed
    expected_model_id = VLM_MODEL_VARIANTS[model_variant]["model_id"]
    url = base_url or f"http://localhost:{port}/v1"

    if base_url is not None:
        model_id = _validate_served_model(url, expected_model_id)
        return make_client(url), model_id

    if _server_proc is not None and _server_proc.poll() is None:
        model_id = _validate_served_model(url, expected_model_id)
        print(f"[vlm] reusing running vLLM server (pid={_server_proc.pid})")
        return make_client(url), model_id

    start_vllm_server(port, cuda_devices, model_variant, gpu_memory_utilization)
    wait_for_server(url, expected_model_id=expected_model_id)
    _active_managed = True
    return make_client(url), expected_model_id


def _wait_for_port_free(port: int, timeout: float = 30.0, interval: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while _is_local_port_in_use(port):
        if time.monotonic() >= deadline:
            print(f"[vlm] warning: port {port} still in use after {timeout}s")
            return
        time.sleep(interval)


def ensure_vllm_stopped(port: int = DEFAULT_PORT) -> None:
    global _active_managed
    if not _active_managed:
        return
    stop_vllm_server()
    _active_managed = False
    _wait_for_port_free(port)


@contextmanager
def vlm_session(
    port: int = DEFAULT_PORT,
    cuda_devices: str = "0,1",
    base_url: str | None = None,
    model_variant: str = "bf16",
    gpu_memory_utilization: float | None = None,
):
    """Start a vLLM server (unless base_url is given), yield (client, model_id), stop on exit."""
    managed = base_url is None
    try:
        client, model_id = ensure_vllm_running(
            port, cuda_devices, base_url, model_variant, gpu_memory_utilization,
        )
        yield client, model_id
    finally:
        if managed:
            ensure_vllm_stopped(port)


def encode_image_b64(path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def parse_json_response(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        try:
            return json.loads("\n".join(lines))
        except json.JSONDecodeError:
            pass
    return {"raw_response": text, "parse_error": True}

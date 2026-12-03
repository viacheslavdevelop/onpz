"""Lightweight local stack supervisor: starts llama-server + UI/API together."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

import httpx
import uvicorn

from onpz_rag.api.app import create_app
from onpz_rag.config import Settings, load_settings
from onpz_rag.generation.service import RAGService
from onpz_rag.ui.app import launch_ui

DEFAULT_MODEL_NAME = "T-lite-it-2.1-Q4_K_M.gguf"


class LaunchError(RuntimeError):
    """Raised when local stack prerequisites or startup fail."""


def default_ngl() -> int:
    """Use CPU-only on Intel Mac where GPU offload is usually unavailable."""
    is_intel_mac = sys.platform == "darwin" and platform.machine().lower() in {
        "x86_64",
        "i386",
    }
    return 0 if is_intel_mac else 99


def resolve_model_path(explicit: str | Path | None, root_dir: Path) -> Path:
    """Locate the GGUF model file."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = root_dir / path
        path = path.resolve()
        if not path.is_file():
            raise LaunchError(f"Модель не найдена: {path}")
        return path

    models_dir = root_dir / "Models"
    preferred = models_dir / DEFAULT_MODEL_NAME
    if preferred.is_file() and preferred.stat().st_size > 0:
        return preferred.resolve()

    candidates = (
        sorted(p for p in models_dir.glob("*.gguf") if p.stat().st_size > 0)
        if models_dir.is_dir()
        else []
    )
    if len(candidates) == 1:
        return candidates[0].resolve()
    if candidates:
        names = ", ".join(p.name for p in candidates)
        raise LaunchError(f"В Models/ несколько моделей ({names}); укажите нужную через --model.")
    raise LaunchError(f"GGUF-модель не найдена в {models_dir}. Укажите путь через --model.")


def resolve_llama_server(explicit: str | Path | None) -> Path:
    """Locate the llama-server executable."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise LaunchError(f"llama-server не найден по пути: {path}")
        return path

    found = shutil.which("llama-server")
    if found:
        return Path(found).resolve()

    for candidate in (
        Path("/opt/homebrew/bin/llama-server"),
        Path("/usr/local/bin/llama-server"),
    ):
        if candidate.is_file():
            return candidate

    raise LaunchError(
        "llama-server не найден в PATH. Установите llama.cpp (brew install llama.cpp) "
        "или передайте путь через --llama-server."
    )


def build_llama_command(
    server: Path,
    model: Path,
    *,
    host: str,
    port: int,
    ctx_size: int = 8192,
    ngl: int = 99,
    flash_attn: bool = True,
) -> list[str]:
    cmd = [
        str(server),
        "-m",
        str(model),
        "-c",
        str(ctx_size),
        "-ngl",
        str(ngl),
    ]
    if flash_attn:
        cmd.extend(["-fa", "on"])
    cmd.extend(["--jinja", "--host", host, "--port", str(port)])
    return cmd


def is_llama_healthy(base_url: str, timeout_s: float = 1.5) -> bool:
    """Check whether llama-server /health responds with HTTP 2xx."""
    root_url = base_url.rstrip("/")
    if root_url.endswith("/v1"):
        root_url = root_url[:-3]
    try:
        resp = httpx.get(f"{root_url}/health", timeout=timeout_s)
        return 200 <= resp.status_code < 300
    except httpx.HTTPError:
        return False


def wait_for_llama(
    base_url: str,
    *,
    proc: subprocess.Popen,
    timeout_s: float = 120.0,
    poll_interval_s: float = 1.0,
) -> None:
    """Wait until llama-server becomes healthy or exits."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise LaunchError(f"llama-server завершился с кодом {code}.")
        if is_llama_healthy(base_url):
            return
        time.sleep(poll_interval_s)
    raise LaunchError(f"llama-server не ответил на /health за {timeout_s:.0f} с.")


def stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_stack(
    *,
    mode: Literal["ui", "api"] = "ui",
    settings: Settings | None = None,
    llama_server: str | None = None,
    model: str | None = None,
    llama_host: str = "127.0.0.1",
    llama_port: int = 8080,
    ctx_size: int = 8192,
    ngl: int | None = None,
    flash_attn: bool = True,
    timeout_s: float = 120.0,
    ui_host: str | None = None,
    ui_port: int | None = None,
    api_host: str | None = None,
    api_port: int | None = None,
    share: bool = False,
    inbrowser: bool = True,
) -> None:
    """Start llama-server (if not already running) and launch UI or API in-process."""
    cfg = settings or load_settings()
    base_url = f"http://{llama_host}:{llama_port}/v1"
    cfg.llm.base_url = base_url

    proc: subprocess.Popen | None = None
    if is_llama_healthy(base_url):
        print(f"llama-server уже запущен на {base_url}, переиспользую.", flush=True)
    else:
        server_bin = resolve_llama_server(llama_server or os.getenv("LLAMA_SERVER_BIN"))
        model_path = resolve_model_path(model or os.getenv("ONPZ_MODEL_PATH"), cfg.root_dir)
        cmd = build_llama_command(
            server_bin,
            model_path,
            host=llama_host,
            port=llama_port,
            ctx_size=ctx_size,
            ngl=default_ngl() if ngl is None else ngl,
            flash_attn=flash_attn,
        )
        print("Запускаю llama-server:", " ".join(cmd), flush=True)
        popen_kwargs: dict = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        proc = subprocess.Popen(cmd, cwd=str(cfg.root_dir), **popen_kwargs)
        try:
            wait_for_llama(base_url, proc=proc, timeout_s=timeout_s)
        except Exception:
            stop_process(proc)
            raise
        print(f"llama-server готов: {base_url}", flush=True)

    try:
        if mode == "api":
            app = create_app(RAGService.from_settings(cfg))
            uvicorn.run(
                app,
                host=api_host or cfg.server.api_host,
                port=api_port or cfg.server.api_port,
            )
        else:
            launch_ui(
                host=ui_host or cfg.server.ui_host,
                port=ui_port or cfg.server.ui_port,
                share=share,
                inbrowser=inbrowser,
                settings=cfg,
            )
    finally:
        if proc is not None:
            print("Останавливаю llama-server…", flush=True)
            stop_process(proc)

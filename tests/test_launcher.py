"""Tests for the single-command local stack launcher."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from onpz_rag.launcher import (
    DEFAULT_MODEL_NAME,
    LaunchError,
    build_llama_command,
    resolve_llama_server,
    resolve_model_path,
)


class LauncherTest(unittest.TestCase):
    def test_resolve_model_prefers_default_or_single_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "Models"
            models.mkdir()
            default = models / DEFAULT_MODEL_NAME
            default.write_bytes(b"gguf")
            self.assertEqual(resolve_model_path(None, root), default.resolve())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "Models"
            models.mkdir()
            other = models / "other.gguf"
            other.write_bytes(b"gguf")
            self.assertEqual(resolve_model_path(None, root), other.resolve())

    def test_resolve_model_raises_when_missing_or_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(LaunchError):
                resolve_model_path(None, root)

            models = root / "Models"
            models.mkdir()
            (models / "a.gguf").write_bytes(b"a")
            (models / "b.gguf").write_bytes(b"b")
            with self.assertRaises(LaunchError):
                resolve_model_path(None, root)

    def test_resolve_llama_server_explicit_and_which(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "llama-server"
            binary.write_text("", encoding="utf-8")
            self.assertEqual(resolve_llama_server(binary), binary.resolve())
            with patch("onpz_rag.launcher.shutil.which", return_value=str(binary)):
                self.assertEqual(resolve_llama_server(None), binary.resolve())

    def test_build_llama_command_flags(self) -> None:
        cmd = build_llama_command(
            Path("/bin/llama-server"),
            Path("/m/model.gguf"),
            host="127.0.0.1",
            port=8080,
            ctx_size=8192,
            ngl=99,
            flash_attn=True,
        )
        self.assertEqual(
            cmd,
            [
                "/bin/llama-server",
                "-m",
                "/m/model.gguf",
                "-c",
                "8192",
                "-ngl",
                "99",
                "-fa",
                "on",
                "--jinja",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
            ],
        )


if __name__ == "__main__":
    unittest.main()

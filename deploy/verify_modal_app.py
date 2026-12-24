"""Run with the Modal virtualenv's Python using -B -W error."""

import importlib
import re
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import modal


def main():
    entrypoint = Path(__file__).with_name("modal_app.py")
    source = entrypoint.read_text(encoding="utf-8")
    compile(source, str(entrypoint), "exec")
    assert "/home/whale2186" not in source and "/mnt/hdd2" not in source
    assert not re.search(r"(?i)secret|api[_-]?key|token|password|credential", source)

    with (
        patch.object(modal.App, "function", autospec=True, side_effect=modal.App.function) as function,
        patch.object(modal, "asgi_app", wraps=modal.asgi_app) as asgi_app,
    ):
        deployment = importlib.import_module(entrypoint.stem)

    assert isinstance(deployment.app, modal.App)
    assert isinstance(deployment.web, modal.Function)
    function.assert_called_once_with(
        deployment.app,
        image=deployment.image,
        cpu=2.0,
        memory=8192,
        min_containers=0,
        max_containers=1,
        scaledown_window=300,
        timeout=180,
    )
    asgi_app.assert_called_once_with()
    api = ModuleType("src.api")
    api.app = object()
    with patch.dict(sys.modules, {"src.api": api}):
        assert deployment.web.local() is api.app

    print(f"Modal {modal.__version__}: BioMatrix ASGI registration and configuration verified.")


if __name__ == "__main__":
    main()

"""Resolve the tool version for the CLI and reports."""

from importlib.metadata import PackageNotFoundError, version


def tool_version() -> str:
    try:
        return version("targeted-mutation")
    except PackageNotFoundError:
        return "0.12.0"

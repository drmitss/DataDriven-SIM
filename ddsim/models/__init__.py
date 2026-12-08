"""Benchmark models of the paper.  Each module defines MODEL (a ddsim.Model) and CONFIG."""
import importlib
import importlib.util
import os

AVAILABLE = ["biofilm", "linear2d", "tmdd"]


def load(name_or_path: str):
    """Return the module of a built-in model (by name) or of a user file (by path).

    A user file must define ``MODEL`` (ddsim.Model) and may define ``CONFIG`` (dict)
    and/or ``DATA`` (ddsim.Dataset).
    """
    if name_or_path in AVAILABLE:
        return importlib.import_module(f"ddsim.models.{name_or_path}")
    path = os.path.abspath(name_or_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"'{name_or_path}' is neither a built-in model {AVAILABLE} nor a file")
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

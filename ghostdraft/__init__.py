"""Claude plans and assembles; a base language model supplies most of the wording."""

from importlib import import_module
from importlib.util import find_spec


def optional(name: str):
    """A submodule that not every install has, or None if it is not here."""
    return import_module(f"{__name__}.{name}") if find_spec(f"{__name__}.{name}") else None

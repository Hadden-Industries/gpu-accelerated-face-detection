"""Local, in-memory face-compute/1 calls. No models are bundled."""

from ._session import _Session
from .analysis import Session


def open_session() -> Session:
    """Discover the local installation without fetching or selecting a model."""
    return _Session(None)

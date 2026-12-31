"""Local, in-memory face-compute/1 calls. No models are bundled."""

from collections.abc import Callable

from ._profile import _identifier, _validate_scoring
from ._ranking import rank as _rank
from ._session import _Session
from .analysis import Description, Policy, Session, Space
from .gallery import RankFailure, Ranking, RankRequest


def open_session() -> Session:
    """Discover the local installation without fetching or selecting a model."""
    return _Session(None)


def open_gallery_reference(
    *, profile: str, spaces: tuple[Space, ...], policy: Policy, block_size: int = 256,
    cancelled: Callable[[], bool] | None = None,
) -> Session:
    """Open a serial CPU float64 comparison session for supplied vectors only.

    Ordered policy branches are required even at zero weight. The score is
    math.fsum of weighted binary64 math.sumprod dots on decoded FP32 values.
    A "cutoff" threshold, when present, is inclusive. Other thresholds have
    no role in ranking. No score calibration or accelerator parity is implied.
    Invalid configuration raises ValueError. Drop the session to release its
    configuration and cancellation probe. No gallery is retained between calls.
    """
    if (
        not _identifier(profile) or type(block_size) is not int or block_size < 1
        or (cancelled is not None and not callable(cancelled))
    ):
        raise ValueError("invalid gallery settings")
    try:
        dimensions = _validate_scoring(spaces, policy)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid scoring policy or spaces") from None
    description = Description(
        profile=profile, spaces=spaces, policy=policy, detector=None, preprocessing=None,
        weights=(), providers=("cpu-float64",), operations=("rank",),
    )
    return _GallerySession(description, dimensions, block_size, cancelled)


class _GallerySession(_Session):
    """Use inactive pixel operations even with the comparison provider enabled."""

    def __init__(self, description, dimensions, block_size, cancelled):
        super().__init__(None)
        self._description = description
        self._dimensions = dimensions
        self._block_size = block_size
        self._cancelled = cancelled

    def rank(self, request: RankRequest) -> Ranking | RankFailure:
        """Score every eligible face before selecting the requested photo page."""
        return _rank(request, self._description, self._dimensions, self._block_size, self._cancelled)

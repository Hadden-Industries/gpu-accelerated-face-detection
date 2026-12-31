"""Local, in-memory face-compute/1 calls. No models are bundled."""

from collections.abc import Callable

from ._profile import _identifier, _validate_scoring
from ._ranking import rank as _rank
from ._session import _Session
from ._proposals import propose as _propose
from .analysis import Description, Policy, Session, Space
from .gallery import Proposal, ProposeFailure, ProposeRequest, RankFailure, Ranking, RankRequest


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
    Proposals require explicit synthetic policy thresholds "linkage" and
    "attachment" in [-1, 1], "margin" in [0, 2] and integral "support" >= 2
    independent reliable events. Missing or out-of-range values leave rank only.
    Invalid configuration raises ValueError. Drop the session to release its
    configuration and cancellation probe. No gallery is retained between calls.
    """
    dimensions = _gallery_settings(profile, spaces, policy, block_size, cancelled)
    limits = dict(policy.thresholds)
    support = limits.get("support", 0)
    grouping = (
        -1 <= limits.get("linkage", -2) <= 1 and -1 <= limits.get("attachment", -2) <= 1
        and 0 <= limits.get("margin", -1) <= 2 and support >= 2 and support == int(support)
    )
    description = Description(
        profile=profile, spaces=spaces, policy=policy, detector=None, preprocessing=None,
        weights=(), providers=("cpu-float64",), operations=("rank", "propose") if grouping else ("rank",),
    )
    return _GallerySession(description, dimensions, block_size, cancelled)


def open_gallery_cuda(
    *, profile: str, spaces: tuple[Space, ...], policy: Policy, device_index: int = 0,
    block_size: int = 256, cancelled: Callable[[], bool] | None = None,
) -> Session:
    """Open checked FP32 CUDA ranking for supplied vectors only.

    Preload torch 2.16.0+cu132 in a dedicated worker and keep
    torch.backends.cuda.matmul.fp32_precision set to "ieee". Invalid settings
    raise ValueError. An unavailable runtime or failed device probe leaves
    operations empty. No model is selected and no CPU fallback is enabled.
    Each eligible branch must agree within 2**-20 absolute error. All scores,
    cutoffs and ties use the same binary64 reference as open_gallery_reference.
    No gallery or tensor is retained between calls.
    """
    from ._cuda import discover

    dimensions = _gallery_settings(profile, spaces, policy, block_size, cancelled)
    if type(device_index) is not int or device_index < 0:
        raise ValueError("invalid CUDA device index")
    products = discover(device_index)
    description = Description(
        profile=profile, spaces=spaces, policy=policy, detector=None, preprocessing=None,
        weights=(), providers=(f"torch-cuda:{device_index}-float32", "cpu-float64") if products else (),
        operations=("rank",) if products else (),
    )
    return _GallerySession(description, dimensions, block_size, cancelled, products)


def _gallery_settings(profile, spaces, policy, block_size, cancelled):
    if (
        not _identifier(profile) or type(block_size) is not int or block_size < 1
        or (cancelled is not None and not callable(cancelled))
    ):
        raise ValueError("invalid gallery settings")
    try:
        return _validate_scoring(spaces, policy)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid scoring policy or spaces") from None


class _GallerySession(_Session):
    """Use inactive pixel operations even with the comparison provider enabled."""

    def __init__(self, description, dimensions, block_size, cancelled, products=None):
        super().__init__(None)
        self._description = description
        self._dimensions = dimensions
        self._block_size = block_size
        self._cancelled = cancelled
        self._products = products

    def rank(self, request: RankRequest) -> Ranking | RankFailure:
        """Score every eligible face before selecting the requested photo page."""
        if "rank" not in self._description.operations:
            return super().rank(request)
        return _rank(
            request, self._description, self._dimensions, self._block_size, self._cancelled, self._products,
        )

    def propose(self, request: ProposeRequest) -> Proposal | ProposeFailure:
        """Compare against confirmed examples, optionally discovering anonymous groups."""
        if "propose" not in self._description.operations:
            return super().propose(request)
        return _propose(request, self._description, self._dimensions, self._cancelled)

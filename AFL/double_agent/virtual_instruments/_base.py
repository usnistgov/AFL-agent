"""Shared base of the virtual instruments: ``BaseVirtualInstrument`` and the Driver setup helper."""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

from AFL.double_agent._automation_compat import Driver

try:
    from AFL.automation.instrument.VirtualInstrument import VirtualInstrument
except ModuleNotFoundError as exc:
    if exc.name and exc.name.startswith("AFL.automation"):
        # The virtual instrument API is useful without an APIServer. Preserve
        # its public inheritance shape while using the same lightweight Driver
        # fallback as AgentDriver when AFL-automation is not installed.
        VirtualInstrument = Driver
    else:
        raise


def _driver_init(instrument, name: str, overrides: dict | None, afl_home: str | Path | None) -> None:
    """Call ``Driver.__init__`` passing ``afl_home`` only when this Driver accepts it."""
    kwargs = {}
    params = inspect.signature(Driver.__init__).parameters
    if afl_home is not None and (
        "afl_home" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    ):
        kwargs["afl_home"] = afl_home
    Driver.__init__(instrument, name=name, defaults=instrument.gather_defaults(), overrides=overrides, **kwargs)


class BaseVirtualInstrument(VirtualInstrument):
    """Common base of the virtual instruments in :mod:`AFL.double_agent.virtual_instruments`.

    A virtual instrument describes the box it can be measured in as its
    :attr:`design_space`, ``{dimension: (low, high)}``, read by default from the
    ``design_space`` configuration key. :meth:`stratified_grid` samples that box.
    """

    @property
    def design_space(self) -> dict[str, tuple[float, float]]:
        """``{dimension: (low, high)}`` of the space the instrument can be measured in."""
        space = self.config.get("design_space")
        if not space:
            raise NotImplementedError(f"{type(self).__name__} does not define a design_space")
        return {str(name): (float(bounds[0]), float(bounds[1])) for name, bounds in space.items()}

    def stratified_grid(self, n, jitter: bool = True, seed: int | None = None) -> np.ndarray:
        """Stratified sample of :attr:`design_space`: one point per cell of a regular grid.

        Parameters
        ----------
        n : int, sequence of int or dict
            Number of cells along every dimension, per dimension in :attr:`design_space`
            order, or as ``{dimension: count}``.
        jitter : bool
            Draw each point uniformly inside its cell; otherwise return cell centres.
        seed : int, optional
            Seed of the jitter.

        Returns
        -------
        ndarray
            ``(prod(n), n_dimensions)`` points, columns in :attr:`design_space` order.
        """
        space = self.design_space
        if isinstance(n, dict):
            counts = [int(n[name]) for name in space]
        else:
            counts = [int(c) for c in np.broadcast_to(np.asarray(n), (len(space),))]
        if any(c < 1 for c in counts):
            raise ValueError("the number of cells must be positive along every dimension")
        for name, (lo, hi) in space.items():
            if not hi > lo:
                raise ValueError(f"design_space[{name!r}] must have high > low, got {(lo, hi)}")

        widths = np.array([(hi - lo) / c for (lo, hi), c in zip(space.values(), counts)])
        lows = np.array([lo for lo, _ in space.values()])
        cells = np.stack(np.meshgrid(*(np.arange(c) for c in counts), indexing="ij"), axis=-1).reshape(-1, len(space))
        if jitter:
            offsets = np.random.default_rng(seed).uniform(size=cells.shape)
        else:
            offsets = np.full(cells.shape, 0.5)
        return lows + (cells + offsets) * widths

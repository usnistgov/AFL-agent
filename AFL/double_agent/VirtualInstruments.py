"""Deprecated alias of :mod:`AFL.double_agent.virtual_instruments`.

The virtual instruments moved to the :mod:`AFL.double_agent.virtual_instruments` package,
one module per instrument. This module re-exports them so existing imports, configuration
files and saved pipelines that name ``AFL.double_agent.VirtualInstruments.<Class>`` keep
working.
"""

import warnings

from AFL.double_agent.virtual_instruments import *  # noqa: F401,F403
from AFL.double_agent.virtual_instruments import __all__  # noqa: F401
from AFL.double_agent.virtual_instruments._base import BaseVirtualInstrument, VirtualInstrument, _driver_init  # noqa: F401

warnings.warn(
    "AFL.double_agent.VirtualInstruments is deprecated; import from "
    "AFL.double_agent.virtual_instruments instead",
    DeprecationWarning,
    stacklevel=2,
)

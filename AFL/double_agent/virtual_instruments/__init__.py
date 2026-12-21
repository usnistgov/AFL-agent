"""Virtual instruments used in AFL-agent examples, tutorials and local simulations.

Each instrument lives in its own module and can be imported from it directly::

    from AFL.double_agent.virtual_instruments.gaussian import GaussianVirtualInstrument
    from AFL.double_agent.virtual_instruments.parabolic_phase_map import ParabolicPhaseMap
    from AFL.double_agent.virtual_instruments.virtual_sas import VirtualSASInstrument
    from AFL.double_agent.virtual_instruments.protein_glycerol_temperature import (
        ProteinGlycerolTemperaturePhaseMap,
    )
    from AFL.double_agent.virtual_instruments.cyclic_voltammetry import CyclicVoltammetryVirtualInstrument
    from AFL.double_agent.virtual_instruments.block_copolymer import BlockCopolymerWaterOilPhaseMap

or from the package itself::

    from AFL.double_agent.virtual_instruments import ParabolicPhaseMap

Available instruments:

- ``gaussian.GaussianVirtualInstrument``: one-dimensional Gaussian spectra from ``(mu, sigma)``.
- ``parabolic_phase_map.ParabolicPhaseMap``: three-phase map on ``[0, 1]^2`` whose phases
  produce randomly warped curves with 1, 2 or 3 peaks.
- ``virtual_sas.VirtualSASInstrument``: base class simulating SAS curves from a labelled
  phase diagram (alpha-shape hulls + SasView models).
- ``protein_glycerol_temperature.ProteinGlycerolTemperaturePhaseMap``: the
  ``VirtualSASInstrument`` of the protein / glycerol / temperature bioformulation system.
- ``cyclic_voltammetry.CyclicVoltammetryVirtualInstrument``: cyclic voltammograms of a
  catalytic EC' mechanism over the Saveant-Su kinetic zone diagram.
- ``block_copolymer.BlockCopolymerWaterOilPhaseMap``: SANS of the Pluronic P84 / water /
  p-xylene ternary phase map (micellar, hexagonal, cubic and lamellar phases).

All of them derive from ``_base.BaseVirtualInstrument``, which provides the
``design_space`` box and ``stratified_grid`` sampling of it.

Every instrument is an AFL-automation ``Driver`` (a lightweight fallback is used when
AFL-automation is not installed) and can be served as an APIServer through
:class:`AFL.double_agent.VirtualInstrumentDriver.VirtualInstrumentDriver`.
"""

from AFL.double_agent.virtual_instruments._base import BaseVirtualInstrument, VirtualInstrument
from AFL.double_agent.virtual_instruments.block_copolymer import BlockCopolymerWaterOilPhaseMap
from AFL.double_agent.virtual_instruments.cyclic_voltammetry import CyclicVoltammetryVirtualInstrument
from AFL.double_agent.virtual_instruments.gaussian import GaussianVirtualInstrument
from AFL.double_agent.virtual_instruments.parabolic_phase_map import ParabolicPhaseMap
from AFL.double_agent.virtual_instruments.protein_glycerol_temperature import ProteinGlycerolTemperaturePhaseMap
from AFL.double_agent.virtual_instruments.virtual_sas import VirtualSASInstrument

# The instruments that VirtualInstrumentDriver can serve by name. The abstract bases
# (``BaseVirtualInstrument``, ``VirtualInstrument``) are importable but not listed.
__all__ = [
    "BlockCopolymerWaterOilPhaseMap",
    "CyclicVoltammetryVirtualInstrument",
    "GaussianVirtualInstrument",
    "ParabolicPhaseMap",
    "ProteinGlycerolTemperaturePhaseMap",
    "VirtualSASInstrument",
]

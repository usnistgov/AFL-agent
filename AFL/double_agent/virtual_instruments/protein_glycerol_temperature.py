"""Virtual SAS instrument for the protein / glycerol / temperature bioformulation phase map."""

from __future__ import annotations

import numpy as np
import xarray as xr

from AFL.double_agent.virtual_instruments.virtual_sas import VirtualSASInstrument


class ProteinGlycerolTemperaturePhaseMap(VirtualSASInstrument):
    """Virtual SAS instrument for the protein / temperature / glycerol phase map.

    Uses the ``bioformulation_phase_boundaries`` dataset packaged in ``AFL/double_agent/data``,
    three NIST SANS reference configurations, and ``power_law`` / ``sphere`` /
    ``polymer_excl_volume`` SasView models for phases 0 (solid-liquid), 1 (single
    phase) and 2 (liquid-liquid).

    ``measure`` exposes one ``(protein, glycerol)`` composition at several temperatures
    and returns the rows in the layout used by the active learning pipelines.
    """

    instrument_name = "Virtual SAS Instrument (protein/glycerol/temperature)"

    # Full merged dict: the fallback Driver reads only this class's ``defaults`` and the
    # AFL-automation Driver lets parent keys win, so the shared keys must be duplicated.
    defaults = {
        **VirtualSASInstrument.defaults,
        "boundary_dataset": "bioformulation_phase_boundaries",
        "component_limits": {
            "protein": (0.5, 75.0),
            "glycerol": (0.5, 10.0),
            "temperature": (0.5, 45.0),
        },
        "reference_configurations": ["SANS/low_q.ABS", "SANS/med_q.ABS", "SANS/high_q.ABS"],
        "sasview_models": {
            "0": {"model_name": "power_law", "model_kw": {"scale": 1e-7, "background": 1.0, "power": 4.0}},
            "1": {
                "model_name": "sphere",
                "model_kw": {"scale": 0.5, "background": 1.0, "sld": 1.0, "sld_solvent": 6.0, "radius": 10},
            },
            "2": {
                "model_name": "polymer_excl_volume",
                "model_kw": {"scale": 1.0, "background": 1.0, "rg": 100.0},
            },
        },
    }

    def measure(self, protein: float, glycerol: float, temperatures, batch_id: int | None = None) -> xr.Dataset:
        """Expose one composition at several temperatures.

        Parameters
        ----------
        protein, glycerol : float
            Composition held fixed across the temperature sweep.
        temperatures : float or array-like
            Temperatures at which the composition is measured; one sample per value.
        batch_id : int, optional
            Written to ``batch_sample_id`` on every row when given.

        Returns
        -------
        xarray.Dataset
            One sample per temperature with the scattering variables of
            :meth:`VirtualSASInstrument.measure` plus ``design_space`` (``protein``,
            ``temperature``, ``glycerol`` over ``ds_dim``), ``composition`` (``protein``,
            ``glycerol`` over ``component``) and the integer phase labels in ``phases``.
            The ``sample`` coordinate is dropped so successive measurements can be
            concatenated along ``sample`` directly.
        """
        temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float)).reshape(-1)
        values = {"protein": float(protein), "glycerol": float(glycerol)}
        rows = [[values.get(c, t) for c in self.components] for t in temperatures]
        ds = super().measure(rows)
        ds = ds.rename({"composition": "design_space", "component": "ds_dim", "labels": "phases"})
        xy = [c for c in self.components if c != "temperature"]
        ds["composition"] = ds["design_space"].sel(ds_dim=xy).rename({"ds_dim": "component"})
        if batch_id is not None:
            ds["batch_sample_id"] = ("sample", np.full(len(temperatures), int(batch_id)))
        ds.attrs.update({"components": xy, "components_dim": "component", "labels": "phases"})
        return ds.drop_vars("sample")

    def expose(self, protein: float, glycerol: float, temperature: float) -> xr.Dataset:
        """Expose one composition at one temperature and return that single sample.

        This is the per-exposure task of the instrument when it runs as an AFL-automation
        APIServer: the returned dataset has no ``sample`` dimension, so the server writes it
        to Tiled as one run document (with the ``set_sample`` identity in its attributes) and
        ``DoubleAgentDriver.append_dataset`` can stack such entries along its sample dimension.

        Parameters
        ----------
        protein, glycerol, temperature : float
            Design point to expose.

        Returns
        -------
        xarray.Dataset
            The row of :meth:`measure` for this design point with the ``sample`` dimension
            removed: ``I``, ``I_noiseless``, ``dI`` over ``q``, ``design_space`` over
            ``ds_dim``, ``composition`` over ``component`` and the scalar ``phases`` label.
        """
        ds = self.measure(protein, glycerol, [float(temperature)])
        return ds.isel(sample=0, drop=True)

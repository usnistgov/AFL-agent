"""Cyclic voltammetry of a molecular catalyst over the EC' kinetic zone diagram."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from AFL.double_agent.virtual_instruments._base import BaseVirtualInstrument, _driver_init


class CyclicVoltammetryVirtualInstrument(BaseVirtualInstrument):
    """Cyclic voltammetry of a molecular catalyst over the EC' kinetic zone diagram.

    Catalytic EC' mechanism, with the catalyst ``P/Q`` and substrate ``A``::

        P + e-  <=>  Q          at the electrode (reversible, standard potential E0)
        Q + A   -->  P + B      in solution (second order, rate constant k)

    The design space is that of the Savéant–Su kinetic zone diagram:

    * ``log_gamma`` = ``log10(C_A / C_P)`` - excess factor;
    * ``log_lambda`` = ``log10((RT/F) k C_P / v)`` - kinetic parameter.

    :meth:`measure` simulates a cyclic voltammogram at any point of that space with a
    finite-difference solver (:meth:`simulate`). Currents are dimensionless,
    ``psi = i / (F S C_P sqrt(D F v / RT))`` with reduction positive, against the
    potential ``E - E0`` in volts. The instrument returns curves only; the waveform
    regimes (zones) are left to the analysis of the measured data.

    Parameters
    ----------
    overrides : dict, optional
        Override any key in ``defaults``.
    afl_home : str | Path, optional
        Passed to the AFL-automation Driver when available.
    """

    instrument_name = "Virtual Cyclic Voltammetry (EC' catalysis)"
    components = ["log_gamma", "log_lambda"]

    FARADAY = 96485.33212  # C mol^-1
    GAS_CONSTANT = 8.314462618  # J mol^-1 K^-1

    defaults = {
        "design_space": {"log_gamma": (-1.0, 4.0), "log_lambda": (-3.0, 4.0)},
        "E_start": 0.40,  # V vs E0
        "E_switch": -0.25,  # V vs E0
        "E_step": 0.001,  # V
        "temperature": 298.15,  # K
        "first_step": 0.05,  # first grid cell relative to the reaction layer
        "grid_expansion": 1.08,  # geometric expansion of the spatial grid
        "noise": 0.0,  # Gaussian noise relative to each curve's maximum current
        "random_seed": 7,
        "n_jobs": 1,
    }

    def __init__(
        self,
        overrides: dict | None = None,
        afl_home: str | Path | None = None,
    ) -> None:
        self.app = None
        _driver_init(self, type(self).__name__, overrides, afl_home)
        self.__instrument_name__ = self.instrument_name
        self.status_txt = "Idle"
        self._rng = np.random.default_rng(int(self.config["random_seed"]))
        if list(self.design_space) != self.components:
            raise ValueError(f"design_space must have the dimensions {self.components}")

    @classmethod
    def design_point(
        cls,
        k: float,
        catalyst_concentration: float,
        substrate_concentration: float,
        scan_rate: float,
        temperature: float = 298.15,
    ) -> tuple[float, float]:
        """``(log_gamma, log_lambda)`` of an experiment.

        ``k`` in M^-1 s^-1, concentrations in M and ``scan_rate`` in V/s.
        """
        lam = cls.GAS_CONSTANT * temperature / cls.FARADAY * k * catalyst_concentration / scan_rate
        gamma = substrate_concentration / catalyst_concentration
        return float(np.log10(gamma)), float(np.log10(lam))

    @property
    def thermal_voltage(self) -> float:
        """``RT/F`` in volts."""
        return self.GAS_CONSTANT * float(self.config["temperature"]) / self.FARADAY

    def _solver_kwargs(self) -> dict:
        f = self.thermal_voltage
        return {
            "theta_start": float(self.config["E_start"]) / f,
            "theta_switch": float(self.config["E_switch"]) / f,
            "dtheta": float(self.config["E_step"]) / f,
            "first_step": float(self.config["first_step"]),
            "expansion": float(self.config["grid_expansion"]),
        }

    def simulate(self, log_gamma: float, log_lambda: float):
        """Noiseless ``(potential [V vs E0], psi, substrate_surface)`` at one design point."""
        theta, psi, surface = self._solve(log_gamma, log_lambda, **self._solver_kwargs())
        return theta * self.thermal_voltage, psi, surface

    @staticmethod
    def _solve(
        log_gamma: float,
        log_lambda: float,
        theta_start: float = 15.5,
        theta_switch: float = -9.7,
        dtheta: float = 0.04,
        first_step: float = 0.05,
        expansion: float = 1.08,
        max_newton: int = 10,
    ):
        """Dimensionless cyclic voltammogram of the catalytic EC' mechanism.

        Mechanism: ``P + e- <=> Q`` (reversible, standard potential ``E0``) at the electrode
        and ``Q + A -> P + B`` (second-order, rate constant ``k``) in solution, with equal
        diffusion coefficients and semi-infinite planar diffusion. In dimensionless form,
        with concentrations normalised by ``C_P``, space by ``sqrt(RT D / F v)`` and time by
        ``RT / F v``::

            dq/dt = d2q/dy2 - lambda * q * a       (p = 1 - q everywhere)
            da/dt = d2a/dy2 - lambda * q * a       a(t=0) = gamma

        with ``q(0, t) = 1 / (1 + exp(theta))`` (Nernst), ``da/dy(0, t) = 0`` and bulk
        values ``q = 0``, ``a = gamma``. The equations are solved with a fully implicit
        finite-volume scheme on an exponentially expanding grid whose first cell resolves
        the reaction layer ``1 / sqrt(lambda * max(gamma, 1))``; the nonlinear term is
        handled by Newton iterations with a banded solver.

        Parameters
        ----------
        log_gamma, log_lambda : float
            ``log10`` of the excess factor ``gamma = C_A / C_P`` and of the kinetic
            parameter ``lambda = (RT/F) k C_P / v``.
        theta_start, theta_switch : float
            Start and switching potentials ``F (E - E0) / RT``. The scan goes from
            ``theta_start`` down to ``theta_switch`` and back.
        dtheta : float
            Potential (and time) step in units of ``RT/F``.
        first_step, expansion : float
            First grid cell relative to the reaction layer thickness and the geometric
            expansion factor of the spatial grid.
        max_newton : int
            Maximum Newton iterations per time step.

        Returns
        -------
        theta : ndarray
            Dimensionless potential ``F (E - E0) / RT`` at every step.
        psi : ndarray
            Dimensionless current ``i / (F S C_P sqrt(D F v / RT))``, reduction positive.
            The catalyst-only reversible peak is 0.4463.
        substrate_surface : ndarray
            Substrate concentration at the electrode relative to the bulk, ``a(0) / gamma``.
        """
        from scipy.linalg import solve_banded

        lam = 10.0 ** float(log_lambda)
        gamma = 10.0 ** float(log_gamma)
        if not np.isfinite(lam * gamma):
            raise ValueError("log_gamma and log_lambda must be finite")
        if theta_start <= theta_switch:
            raise ValueError("theta_start must be greater than theta_switch")

        n_half = int(np.ceil((theta_start - theta_switch) / dtheta))
        dtheta = (theta_start - theta_switch) / n_half
        theta = np.concatenate(
            [theta_start - dtheta * np.arange(n_half + 1), theta_switch + dtheta * np.arange(1, n_half + 1)]
        )

        # spatial grid: nodes 0..N, node N held at bulk values
        y_max = 6.0 * np.sqrt(dtheta * (theta.size - 1))
        h0 = min(first_step / np.sqrt(max(1.0, lam * max(gamma, 1.0))), 0.02)
        n_cells = int(np.ceil(np.log(1.0 + y_max * (expansion - 1.0) / h0) / np.log(expansion)))
        h = h0 * expansion ** np.arange(n_cells)
        n = h.size
        volume = np.empty(n)
        volume[0] = h[0] / 2.0
        volume[1:] = (h[:-1] + h[1:]) / 2.0
        g_right = 1.0 / h
        g_left = np.zeros(n)
        g_left[1:] = 1.0 / h[:-1]

        # banded Jacobian with interleaved unknowns z = [q0, a0, q1, a1, ...]; ab[2 + i - j, j] = A[i, j]
        ab_static = np.zeros((5, 2 * n))
        diffusion_diag = volume / dtheta + g_right + g_left
        ab_static[0, 2:-1:2] = -g_right[:-1]  # q_i -> q_{i+1}
        ab_static[0, 3::2] = -g_right[:-1]  # a_i -> a_{i+1}
        ab_static[4, 0:-2:2] = -g_left[1:]  # q_i -> q_{i-1}
        ab_static[4, 1:-2:2] = -g_left[1:]  # a_i -> a_{i-1}
        ab_static[0, 2] = 0.0  # q_0 is a Dirichlet node

        q = np.zeros(n)
        a = np.full(n, gamma)
        psi = np.zeros(theta.size)
        surface = np.ones(theta.size)
        tol = 1e-10 * max(1.0, gamma)
        q_left = np.empty(n)
        q_right = np.empty(n)
        a_left = np.empty(n)
        a_right = np.empty(n)
        residual = np.empty(2 * n)

        for step in range(1, theta.size):
            q_surface = 1.0 / (1.0 + np.exp(theta[step]))
            q_old, a_old = q.copy(), a.copy()
            q[0] = q_surface
            for _ in range(max_newton):
                q_left[0], q_left[1:] = 0.0, q[:-1]
                q_right[:-1], q_right[-1] = q[1:], 0.0
                a_left[0], a_left[1:] = 0.0, a[:-1]
                a_right[:-1], a_right[-1] = a[1:], gamma
                rate = lam * q * a
                res_q = volume * (q - q_old) / dtheta - g_right * (q_right - q) + g_left * (q - q_left) + volume * rate
                res_a = volume * (a - a_old) / dtheta - g_right * (a_right - a) + g_left * (a - a_left) + volume * rate
                res_q[0] = q[0] - q_surface
                residual[0::2], residual[1::2] = res_q, res_a

                ab = ab_static.copy()
                ab[2, 0::2] = diffusion_diag + volume * lam * a
                ab[2, 1::2] = diffusion_diag + volume * lam * q
                ab[1, 1::2] = volume * lam * q  # dq-eqn / da
                ab[3, 0::2] = volume * lam * a  # da-eqn / dq
                ab[2, 0], ab[1, 1] = 1.0, 0.0  # Dirichlet row for q_0
                delta = solve_banded((2, 2), ab, -residual, overwrite_ab=True, check_finite=False)
                q += delta[0::2]
                a += delta[1::2]
                if np.max(np.abs(delta)) < tol:
                    break
            np.maximum(a, 0.0, out=a)
            # flux of Q generated at the electrode from the boundary control volume
            psi[step] = volume[0] * ((q[0] - q_old[0]) / dtheta + lam * q[0] * a[0]) - g_right[0] * (q[1] - q[0])
            surface[step] = a[0] / gamma

        psi[0] = psi[1]
        return theta, psi, surface



    def measure(self, parameters) -> xr.Dataset:
        """Measure one or more ``(log_gamma, log_lambda)`` rows.

        Returns
        -------
        xarray.Dataset
            ``composition`` over ``(sample, component)``; ``current`` (with noise),
            ``current_noiseless``, ``current_normalized`` (noiseless current divided by
            its maximum) and ``substrate_surface`` (substrate at the electrode relative to
            the bulk) over ``(sample, step)``. The ``step`` dimension carries
            ``potential`` (V vs E0) and ``scan`` (``"forward"``/``"reverse"``) coordinates.
        """
        parameters = np.atleast_2d(np.asarray(parameters, dtype=float))
        if parameters.ndim != 2 or parameters.shape[1] != len(self.components):
            raise ValueError(f"parameters must have shape (n_samples, 2) with columns {self.components}")
        if not np.isfinite(parameters).all():
            raise ValueError("log_gamma and log_lambda must be finite")

        self.status_txt = f"Simulating {len(parameters)} voltammograms"
        kwargs = self._solver_kwargs()
        solve = type(self)._solve
        n_jobs = int(self.config.get("n_jobs", 1) or 1)
        results = None
        if n_jobs != 1 and len(parameters) > 1:
            try:
                from joblib import Parallel, delayed
            except ModuleNotFoundError:  # pragma: no cover - joblib ships with scikit-learn
                pass
            else:
                results = Parallel(n_jobs=n_jobs)(delayed(solve)(g, l, **kwargs) for g, l in parameters)
        if results is None:
            results = [solve(g, l, **kwargs) for g, l in parameters]
        self.status_txt = "Idle"

        theta = results[0][0]
        psi = np.stack([r[1] for r in results])
        surface = np.stack([r[2] for r in results])
        scale = np.max(np.abs(psi), axis=1, keepdims=True)
        noise = float(self.config["noise"])
        current = psi + self._rng.normal(size=psi.shape) * noise * scale if noise > 0 else psi.copy()
        n_half = (theta.size - 1) // 2
        scan = np.where(np.arange(theta.size) <= n_half, "forward", "reverse")

        return xr.Dataset(
            data_vars={
                "composition": (("sample", "component"), parameters),
                "current": (("sample", "step"), current),
                "current_noiseless": (("sample", "step"), psi),
                "current_normalized": (("sample", "step"), psi / scale),
                "substrate_surface": (("sample", "step"), surface),
            },
            coords={
                "sample": np.arange(parameters.shape[0]),
                "component": list(self.components),
                "step": np.arange(theta.size),
                "potential": (("step",), theta * self.thermal_voltage, {"units": "V vs E0"}),
                "scan": (("step",), scan),
            },
            attrs={
                "components": list(self.components),
                "components_dim": "component",
                "current_units": "i / (F S C_P sqrt(D F v / RT)), reduction positive",
            },
        )

    def expose(self, log_gamma: float, log_lambda: float) -> xr.Dataset:
        """Measure one design point and return it without the ``sample`` dimension."""
        return self.measure([[float(log_gamma), float(log_lambda)]]).isel(sample=0, drop=True)

    def status(self) -> list[str]:
        return [
            self.status_txt,
            *(f"{name} range={bounds}" for name, bounds in self.design_space.items()),
            f"Noise Level={self.config['noise']}",
        ]

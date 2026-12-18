"""Pluronic block copolymer / water / oil ternary phase map with simulated SANS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from AFL.double_agent.virtual_instruments._base import BaseVirtualInstrument, _driver_init

# Bragg reflections as ((h, k, l) or (h, k), multiplicity). Hexagonal q_hk = 4 pi / (sqrt(3) a) sqrt(h^2 + hk + k^2);
# cubic q_hkl = 2 pi sqrt(h^2 + k^2 + l^2) / a; lamellar q_h = 2 pi h / d.
_HEX_REFLECTIONS = [((1, 0), 6), ((1, 1), 6), ((2, 0), 6), ((2, 1), 12), ((3, 0), 6), ((2, 2), 6), ((3, 1), 12)]
_IM3M_REFLECTIONS = [((1, 1, 0), 12), ((2, 0, 0), 6), ((2, 1, 1), 24), ((2, 2, 0), 12), ((3, 1, 0), 24),
                     ((2, 2, 2), 8), ((3, 2, 1), 48)]
_FD3M_REFLECTIONS = [((1, 1, 1), 8), ((2, 2, 0), 12), ((3, 1, 1), 24), ((2, 2, 2), 8), ((4, 0, 0), 6),
                     ((3, 3, 1), 24), ((4, 2, 2), 24), ((3, 3, 3), 32), ((4, 4, 0), 12), ((5, 3, 1), 48),
                     ((4, 4, 2), 24), ((5, 3, 3), 24), ((5, 5, 1), 24)]
# Ia3d (gyroid): structure factors of a minimal-surface film are not those of discrete particles; the
# relative peak intensities (multiplicity included) follow the usual lyotropic pattern: a dominant
# 211, a 220 shoulder at 2/sqrt(3) of it and weak higher orders.
_IA3D_REFLECTIONS = [((2, 1, 1), 1.0), ((2, 2, 0), 0.45), ((3, 2, 1), 0.04), ((4, 0, 0), 0.05), ((4, 2, 0), 0.05),
                     ((3, 3, 2), 0.03), ((4, 2, 2), 0.03)]


def _sphere_amplitude(x):
    """Normalised sphere form-factor amplitude ``3 j1(x) / x``."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-6)
    return np.where(x < 1e-3, 1.0 - x**2 / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / x**3)


def _cylinder_amplitude(x):
    """Normalised cross-section amplitude ``2 J1(x) / x`` of an infinitely long cylinder."""
    from scipy.special import j1

    x = np.maximum(np.asarray(x, dtype=float), 1e-6)
    return np.where(x < 1e-3, 1.0 - x**2 / 8.0, 2.0 * j1(x) / x)


def _percus_yevick(q, radius, eta):
    """Hard-sphere structure factor (Percus-Yevick closure) for spheres of ``radius`` at volume fraction ``eta``."""
    eta = float(np.clip(eta, 0.0, 0.49))
    if eta <= 0:
        return np.ones_like(q)
    alpha = (1 + 2 * eta) ** 2 / (1 - eta) ** 4
    beta = -6 * eta * (1 + eta / 2) ** 2 / (1 - eta) ** 4
    gamma = eta * alpha / 2
    x = 2 * q * radius
    s_zero = (1 - eta) ** 4 / (1 + 2 * eta) ** 2
    xs = np.maximum(x, 0.5)  # the closed form cancels catastrophically for small x
    sin, cos = np.sin(xs), np.cos(xs)
    g = (alpha / xs**2 * (sin - xs * cos)
         + beta / xs**3 * (2 * xs * sin + (2 - xs**2) * cos - 2)
         + gamma / xs**5 * (-xs**4 * cos + 4 * ((3 * xs**2 - 6) * cos + (xs**3 - 6 * xs) * sin + 6)))
    s = 1.0 / (1.0 + 24 * eta * g / xs)
    # below x = 0.5 interpolate quadratically from S(0), which is smooth there
    s_half = s[np.argmin(np.abs(xs - 0.5))] if np.any(x < 0.5) else None
    if s_half is not None:
        small = x < 0.5
        s = np.where(small, s_zero + (s_half - s_zero) * (x / 0.5) ** 2, s)
    return s


class BlockCopolymerWaterOilPhaseMap(BaseVirtualInstrument):
    """Small-angle neutron scattering from the lyotropic phase map of a block copolymer / water / oil system.

    The default model is the ternary of Pluronic P84 ((EO)19(PO)43(EO)19), heavy water and p-xylene at
    25 C of Alexandridis, Olsson & Lindman, *Langmuir* 1998, 14, 2627, which is the reference phase map of
    the in silico agent tuning in Martin et al., *Chem. Mater.* 2025, 37, 4272. Nine single-phase regions
    (normal and reverse micellar solutions L1/L2, micellar cubics I1 (Im3m) / I2 (Fd3m), hexagonals H1/H2,
    bicontinuous cubics V1/V2 (Ia3d) and the lamellar phase La) are separated by two- and three-phase
    dispersions, labelled ``"D"``.

    The design space is ``(copolymer, oil)`` in mass fractions; water makes up the balance
    (``copolymer + oil <= 1``). The phase boundaries are polygons in that plane, given by the
    ``phase_boundaries`` configuration key (a JSON file, the stem of a JSON file in
    ``AFL/double_agent/data``, or a dict ``{"phases": {name: [ring, ...]}}`` with every ring a list of
    ``[copolymer, oil]`` vertices). The default, ``p84_water_xylene_25C_phase_boundaries``, holds the
    boundaries digitized from Fig. 11 of the Langmuir reference; set it to ``None`` to start empty.

    Scattering model (everything in absolute units, cm^-1):

    * Volume fractions follow from the mass fractions with the component densities; the polar
      domain holds PEO and water, the apolar domain PPO and oil, and their contrast comes from the
      neutron scattering length densities (heavy water against hydrogenous polymer and oil).
    * One interfacial area per PEO block, decreasing linearly with the copolymer volume fraction
      (``interfacial_area``), fixes every structural length through the space-filling relations of
      the reference (lamellar ``d = v_p / (a_p Phi_p)``, cylinder and sphere radii, cubic cells with
      ``N`` micelles), times a per-phase ``lattice_calibration`` that matches the measured lattice
      parameters. Structures therefore swell and shrink across each region, as measured.
    * Liquid-crystalline phases: Bragg reflections of their space group, weighted by multiplicity,
      by the domain form factor at the reflection and by a Debye-Waller factor, broadened by grain
      size and paracrystalline disorder, carrying a fixed fraction of the two-phase scattering
      invariant ``2 pi^2 f (1 - f) drho^2``; the rest is diffuse domain scattering. Grain boundaries
      add a weak Porod term.
    * Micellar solutions: polydisperse spheres (apolar cores in L1, polar cores in L2) with a
      Percus-Yevick hard-sphere structure factor.
    * Dispersions (``"D"``): the two nearest single phases coexist; the pattern is their lever-rule
      weighted sum (each evaluated at its nearest boundary composition, since tie lines were not
      measured) plus Porod scattering from the macroscopic domains with the contrast between them.
    * Instrument: the q-grid, Gaussian resolution and counting uncertainties come from reference
      SANS configurations (``reference_configurations``), stitched without overlap
      (:attr:`segments`); counting noise scales with ``sqrt(I / I_ref)`` times ``noise``, and every
      configuration gets a random scale error (``stitch_error``) as when stitching detector distances.

    Parameters
    ----------
    overrides : dict, optional
        Override any key in ``defaults``.
    afl_home : str | Path, optional
        Passed to the AFL-automation Driver when available.
    """

    instrument_name = "Virtual SANS (block copolymer / water / oil phase map)"
    components = ["copolymer", "oil"]
    single_phases = ("L1", "I1", "H1", "V1", "La", "V2", "H2", "I2", "L2")
    multiphase_label = "D"

    defaults = {
        "phase_boundaries": "p84_water_xylene_25C_phase_boundaries",
        "design_space": {"copolymer": (0.0, 1.0), "oil": (0.0, 1.0)},
        "reference_configurations": ["SANS/low_q.ABS", "SANS/med_q.ABS", "SANS/high_q.ABS"],
        "noise": 1.0,  # multiplies the counting uncertainty of the reference configurations
        "stitch_error": 0.02,  # relative s.d. of the scale of every configuration (with noise > 0)
        "trim_overlaps": True,  # cut overlapping configurations at a seam instead of interleaving them
        "random_seed": 7,
        # copolymer: P84, (EO)19(PO)43(EO)19
        "copolymer_volume": 6660.0,  # A^3 per molecule
        "peo_mass_fraction": 0.40,
        "density": {"peo": 1.13, "ppo": 1.00, "water": 1.107, "oil": 0.861},  # g/cm^3 (water = D2O)
        "sld": {"peo": 0.57e-6, "ppo": 0.34e-6, "water": 6.36e-6, "oil": 0.80e-6},  # A^-2
        "interfacial_area": {"phi_low": 0.4, "area_low": 125.0, "phi_high": 0.8, "area_high": 100.0},  # A^2
        # measured / space-filling lattice parameter at the reference compositions
        "lattice_calibration": {"La": 1.0, "H1": 0.944, "H2": 1.0, "I1": 0.88, "I2": 0.918, "V1": 1.0, "V2": 1.0},
        # Ia3d cells measured at 62.5/37.5/0 (V1, a = 247 A) and 70/15/15 (V2, a = 221 A) wt% copolymer/water/oil
        "gyroid_reference": {"V1": [0.625, 0.0, 247.0], "V2": [0.70, 0.15, 221.0]},
        "micelles_per_cell": {"I1": 2, "I2": 24},  # Im3m (body centred) and Fd3m
        "corona_thickness": {"L1": 35.0, "L2": 20.0},  # A, hard-sphere shell around the micelle cores
        "polydispersity": 0.12,  # relative s.d. of micelle radii
        "bragg_fraction": 0.85,  # share of the invariant in Bragg reflections of ordered phases
        "grain_size": 3000.0,  # A; Scherrer width of the reflections
        "lattice_disorder": 0.012,  # relative paracrystalline width growth with q
        "debye_waller": 6.0,  # A, interface fluctuation amplitude
        "grain_boundary_area": 5e-6,  # A^-1, interface per volume of grain boundaries (Porod)
        "dispersion_domain_size": 5000.0,  # A, macroscopic domains of coexisting phases (Porod)
        "incoherent_background": {"water": 0.05, "hydrogenous": 0.9},  # cm^-1 per volume fraction
    }

    def __init__(self, overrides: dict | None = None, afl_home: str | Path | None = None) -> None:
        self.app = None
        _driver_init(self, type(self).__name__, overrides, afl_home)
        self.__instrument_name__ = self.instrument_name
        self.status_txt = "Idle"
        self._rng = np.random.default_rng(int(self.config["random_seed"]))
        self.boundaries: dict = {}
        self.reference_data: list[dict] = []
        if self.config.get("phase_boundaries") is not None:
            self.load_phase_boundaries(self.config["phase_boundaries"])
        for path in self.config.get("reference_configurations") or []:
            self.add_configuration_from_file(path, reset=False)

    def load_phase_boundaries(self, source) -> None:
        """Load single-phase regions from a JSON file or dict ``{"phases": {name: [ring, ...]}}``.

        ``source`` may also be the stem of a JSON file in ``AFL/double_agent/data``. Rings are lists of
        ``[copolymer, oil]`` mass-fraction vertices; a phase may have several rings.
        """
        import json

        import shapely
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        if not isinstance(source, dict):
            path = Path(source).expanduser()
            if not path.exists():
                from AFL.double_agent.data import get_data_dir

                packaged = get_data_dir() / f"{source}.json"
                if not packaged.exists():
                    raise FileNotFoundError(f"no phase boundaries at {path} or {packaged}")
                path = packaged
            source = json.loads(path.read_text())
        phases = source.get("phases", source)
        self.boundary_metadata = {k: v for k, v in source.items() if k != "phases"}
        boundaries = {}
        for name, rings in phases.items():
            polygons = [Polygon(np.asarray(ring, dtype=float)).buffer(0) for ring in rings]
            geometry = unary_union([p for p in polygons if not p.is_empty])
            if geometry.is_empty:
                raise ValueError(f"phase {name!r} has no area")
            shapely.prepare(geometry)
            boundaries[str(name)] = geometry
        self.boundaries = boundaries

    @property
    def phases(self) -> list[str]:
        """Single-phase labels in the order of the curvature sequence, then any others."""
        ordered = [p for p in self.single_phases if p in self.boundaries]
        return ordered + [p for p in self.boundaries if p not in ordered]

    @staticmethod
    def water(points) -> np.ndarray:
        """Water mass fraction ``1 - copolymer - oil`` of ``(n, 2)`` points."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return 1.0 - points[:, 0] - points[:, 1]

    def _check(self, points) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"compositions must have shape (n_samples, 2) with columns {self.components}")
        if not np.isfinite(points).all():
            raise ValueError("compositions must be finite")
        if (points < -1e-9).any() or (points.sum(1) > 1 + 1e-9).any():
            raise ValueError("compositions must satisfy copolymer, oil >= 0 and copolymer + oil <= 1")
        return np.clip(points, 0.0, 1.0)

    def phase(self, points) -> np.ndarray:
        """Ground-truth label of every composition: a single-phase name or ``"D"`` (dispersion)."""
        import shapely

        if not self.boundaries:
            raise ValueError("load_phase_boundaries before asking for phases")
        points = self._check(points)
        labels = np.full(len(points), self.multiphase_label, dtype=object)
        for name in self.phases:
            inside = shapely.contains_xy(self.boundaries[name], points[:, 0], points[:, 1])
            labels[inside & (labels == self.multiphase_label)] = name
        return labels.astype(str)

    def coexisting(self, point) -> list[tuple[str, float, np.ndarray]]:
        """Phases present at one composition as ``(phase, fraction, composition_of_that_phase)``.

        A single-phase composition returns itself with fraction 1. In a dispersion the two nearest
        single-phase regions coexist; fractions follow the lever rule on the distances to their
        nearest boundary compositions (the tie lines of the reference were not determined).
        """
        import shapely
        from shapely.geometry import Point
        from shapely.ops import nearest_points

        point = self._check(point)[0]
        label = str(self.phase(point[None])[0])
        if label != self.multiphase_label:
            return [(label, 1.0, point)]
        p = Point(point)
        distance = {name: float(geom.distance(p)) for name, geom in self.boundaries.items()}
        nearest = sorted(distance, key=distance.get)[:2]
        result = []
        for name in nearest:
            geom = self.boundaries[name]
            on_boundary = np.asarray(nearest_points(geom, p)[0].coords[0])
            # nudge just inside the region so the structure is that phase's
            centre = np.asarray(geom.representative_point().coords[0])
            inside = on_boundary + 1e-3 * (centre - on_boundary) / max(np.linalg.norm(centre - on_boundary), 1e-12)
            if not shapely.contains_xy(geom, *inside):
                inside = on_boundary
            result.append([name, distance[name], inside])
        d_a, d_b = result[0][1], result[1][1]
        weights = (d_b / (d_a + d_b), d_a / (d_a + d_b)) if d_a + d_b > 0 else (0.5, 0.5)
        return [(name, float(w), comp) for (name, _, comp), w in zip(result, weights)]

    @staticmethod
    def simplex_grid(spacing: float = 0.02) -> np.ndarray:
        """Regular grid of ``(copolymer, oil)`` points with ``copolymer + oil <= 1``."""
        n = int(round(1.0 / spacing))
        c, o = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = c + o <= n
        return np.stack([c[keep], o[keep]], axis=-1) / n

    def stratified_grid(self, n, jitter: bool = True, seed: int | None = None) -> np.ndarray:
        """One point in each of the ``n**2`` congruent triangles that tile the composition simplex.

        ``n`` is the number of subdivisions of every edge (an int; for compatibility a sequence or
        dict uses its first value). Points are uniform inside their triangle (``jitter``) or centroids.
        """
        if isinstance(n, dict):
            n = next(iter(n.values()))
        n = int(np.atleast_1d(n)[0])
        if n < 1:
            raise ValueError("the number of subdivisions must be positive")
        rng = np.random.default_rng(seed)
        triangles = []
        for i in range(n):
            for j in range(n - i):
                triangles.append([(i, j), (i + 1, j), (i, j + 1)])  # upward
                if i + j < n - 1:
                    triangles.append([(i + 1, j), (i, j + 1), (i + 1, j + 1)])  # downward
        vertices = np.asarray(triangles, dtype=float) / n  # (n^2, 3, 2) in (copolymer, oil)
        if jitter:
            u = rng.uniform(size=(len(vertices), 2))
            flip = u.sum(1) > 1
            u[flip] = 1 - u[flip]
            weights = np.column_stack([1 - u.sum(1), u])
        else:
            weights = np.full((len(vertices), 3), 1.0 / 3.0)
        return np.einsum("tv,tvd->td", weights, vertices)

    def sample_simplex(self, n: int, seed: int | None = None) -> np.ndarray:
        """``n`` compositions uniformly distributed over the simplex."""
        w = np.random.default_rng(seed).dirichlet(np.ones(3), size=int(n))
        return w[:, :2]

    def phase_map(self, spacing: float = 0.01) -> xr.Dataset:
        """Ground-truth labels on :meth:`simplex_grid` (for evaluation and figures)."""
        grid = self.simplex_grid(spacing)
        return xr.Dataset(
            {"composition": (("grid", "component"), grid), "labels": (("grid",), self.phase(grid))},
            coords={"component": list(self.components)},
        )

    def add_configuration_from_file(self, path: str | Path, reset: bool = True) -> None:
        """Read a whitespace-delimited ``.ABS`` file with a ``q I dI dq`` header (path or name in the data dir)."""
        path = Path(path)
        if not path.exists():
            from AFL.double_agent.data import get_data_dir

            path = get_data_dir() / path
        table = np.genfromtxt(path, names=True)
        self.add_configuration(q=table["q"], I=table["I"], dI=table["dI"], dq=table["dq"], reset=reset)

    def add_configuration(self, q, I, dI, dq, reset: bool = True) -> None:
        """Add a configuration: q-grid, reference intensity and uncertainty, Gaussian q-resolution (s.d.)."""
        if reset:
            self.reference_data = []
        self.reference_data.append({k: np.asarray(v, dtype=float) for k, v in dict(q=q, I=I, dI=dI, dq=dq).items()})

    @property
    def segments(self) -> list[dict]:
        """The reference configurations as stitched: sorted by q, overlaps trimmed (``trim_overlaps``).

        Where two configurations overlap, the seam is the geometric mean of the overlap: the lower
        configuration keeps ``q < seam``, the upper one ``q >= seam``. Without trimming the points of
        overlapping configurations interleave, and their different resolutions make the stitched curve
        zigzag. Each segment keeps its own resolution and uncertainties and records its configuration
        index (``config``).
        """
        configs = sorted(enumerate(self.reference_data), key=lambda ic: ic[1]["q"].min())
        lows = [c["q"].min() for _, c in configs]
        highs = [c["q"].max() for _, c in configs]
        segments = []
        for k, (index, c) in enumerate(configs):
            keep = np.ones(c["q"].size, dtype=bool)
            if self.config.get("trim_overlaps", True):
                if k > 0 and lows[k] <= highs[k - 1]:
                    keep &= c["q"] >= np.sqrt(lows[k] * highs[k - 1])
                if k + 1 < len(configs) and lows[k + 1] <= highs[k]:
                    keep &= c["q"] < np.sqrt(lows[k + 1] * highs[k])
            segment = {key: value[keep] for key, value in c.items()}
            segment["config"] = np.full(int(keep.sum()), index)
            segments.append(segment)
        return segments

    @property
    def q(self) -> np.ndarray:
        """Stitched q-grid of the reference configurations (sorted)."""
        return np.sort(np.concatenate([s["q"] for s in self.segments]))

    # -- structure ---------------------------------------------------------------------------------
    def volume_fractions(self, copolymer: float, oil: float) -> dict:
        """Volume fractions, polar/apolar split and contrast at one composition (mass fractions in)."""
        rho, sld = self.config["density"], self.config["sld"]
        x_peo = float(self.config["peo_mass_fraction"])
        water = 1.0 - copolymer - oil
        volumes = {
            "peo": copolymer * x_peo / rho["peo"],
            "ppo": copolymer * (1 - x_peo) / rho["ppo"],
            "water": water / rho["water"],
            "oil": oil / rho["oil"],
        }
        total = sum(volumes.values())
        phi = {k: v / total for k, v in volumes.items()}
        polar = phi["peo"] + phi["water"]
        apolar = phi["ppo"] + phi["oil"]
        sld_polar = (phi["peo"] * sld["peo"] + phi["water"] * sld["water"]) / max(polar, 1e-12)
        sld_apolar = (phi["ppo"] * sld["ppo"] + phi["oil"] * sld["oil"]) / max(apolar, 1e-12)
        mean_sld = sum(phi[k] * sld[k] for k in phi)
        return {
            **{f"phi_{k}": v for k, v in phi.items()},
            "phi_copolymer": phi["peo"] + phi["ppo"],
            "apolar": apolar,
            "polar": polar,
            "contrast": sld_polar - sld_apolar,
            "mean_sld": mean_sld,
        }

    def interfacial_area(self, phi_copolymer: float) -> float:
        """Area per PEO block (A^2), linear in the copolymer volume fraction between the reference points."""
        p = self.config["interfacial_area"]
        slope = (p["area_high"] - p["area_low"]) / (p["phi_high"] - p["phi_low"])
        area = p["area_low"] + slope * (phi_copolymer - p["phi_low"])
        return float(np.clip(area, min(p["area_low"], p["area_high"]) - 10, max(p["area_low"], p["area_high"]) + 10))

    def structure(self, phase: str, copolymer: float, oil: float) -> dict:
        """Structural lengths (A) of ``phase`` at a composition, from the space-filling relations."""
        vf = self.volume_fractions(copolymer, oil)
        phi_p, v_p = max(vf["phi_copolymer"], 1e-6), float(self.config["copolymer_volume"])
        area = self.interfacial_area(phi_p)
        calib = self.config["lattice_calibration"]
        f = vf["apolar"]
        out = {"phase": phase, "phi_copolymer": phi_p, "apolar": f, "interfacial_area": area}
        if phase == "La":
            d = v_p / (area * phi_p) * calib.get("La", 1.0)
            out.update(d=d, thickness=d * f, q_star=2 * np.pi / d)
        elif phase in ("H1", "H2"):
            frac = f if phase == "H1" else 1.0 - f  # cylinders are apolar (normal) or polar (reverse)
            g = np.sqrt(np.sqrt(3) * frac / (2 * np.pi))
            a = 2 * np.pi * g * v_p / (np.sqrt(3) * phi_p * area) * calib.get(phase, 1.0)
            out.update(a=a, radius=g * a, cylinder_fraction=frac, q_star=4 * np.pi / (np.sqrt(3) * a))
        elif phase in ("I1", "I2"):
            frac = f if phase == "I1" else 1.0 - f
            n = float(self.config["micelles_per_cell"][phase])
            a = (36 * np.pi * n * frac**2) ** (1 / 3) * v_p / (2 * phi_p * area) * calib.get(phase, 1.0)
            radius = a * (3 * frac / (4 * np.pi * n)) ** (1 / 3)
            first = np.sqrt(2) if phase == "I1" else np.sqrt(3)
            out.update(a=a, radius=radius, sphere_fraction=frac, q_star=2 * np.pi * first / a)
        elif phase in ("V1", "V2"):
            c_ref, o_ref, a_ref = self.config["gyroid_reference"][phase]
            vf_ref = self.volume_fractions(c_ref, o_ref)
            ref = vf_ref["phi_copolymer"] * self.interfacial_area(vf_ref["phi_copolymer"])
            a = a_ref * ref / (phi_p * area) * calib.get(phase, 1.0)  # cell scales like interface per volume
            out.update(a=a, film_fraction=f if phase == "V2" else 1.0 - f, q_star=2 * np.pi * np.sqrt(6) / a)
        elif phase in ("L1", "L2"):
            frac = f if phase == "L1" else 1.0 - f
            # sphere radius from volume / interface of the cores: R = 3 V / A
            radius = 3 * frac * v_p / (2 * area * phi_p)
            radius = float(np.clip(radius, 15.0, 120.0))
            r_hs = radius + float(self.config["corona_thickness"][phase])
            eta = float(np.clip(frac * (r_hs / radius) ** 3, 0.0, 0.45))
            out.update(radius=radius, hard_sphere_radius=r_hs, hard_sphere_fraction=eta, core_fraction=frac,
                       q_star=np.pi / r_hs)
        else:
            raise KeyError(f"no structural model for phase {phase!r}")
        return out

    def _peaks(self, s: dict):
        """``(q_hkl, weight)`` of the Bragg reflections of an ordered phase (weights before normalisation)."""
        phase = s["phase"]
        if phase == "La":
            orders = np.arange(1, 7)
            q = 2 * np.pi * orders / s["d"]
            f = np.clip(s["thickness"] / s["d"], 1e-3, 1 - 1e-3)
            weight = (np.sin(np.pi * orders * f) / (np.pi * orders)) ** 2
        elif phase in ("H1", "H2"):
            hk = np.array([np.sqrt(h * h + h * k + k * k) for (h, k), _ in _HEX_REFLECTIONS])
            q = 4 * np.pi / (np.sqrt(3) * s["a"]) * hk
            mult = np.array([m for _, m in _HEX_REFLECTIONS], dtype=float)
            # 2D powder: Lorentz factor 1/q (the generic 1/q^2 applied below is undone by one power of q)
            weight = mult * _cylinder_amplitude(q * s["radius"]) ** 2 * q
        elif phase in ("I1", "I2"):
            table = _IM3M_REFLECTIONS if phase == "I1" else _FD3M_REFLECTIONS
            m = np.array([np.sqrt(sum(i * i for i in hkl)) for hkl, _ in table])
            q = 2 * np.pi * m / s["a"]
            mult = np.array([mm for _, mm in table], dtype=float)
            weight = mult * _sphere_amplitude(q * s["radius"]) ** 2
        elif phase in ("V1", "V2"):
            m = np.array([np.sqrt(sum(i * i for i in hkl)) for hkl, _ in _IA3D_REFLECTIONS])
            q = 2 * np.pi * m / s["a"]
            # tabulated relative peak intensities: undo the generic 1/q^2 applied below
            weight = np.array([w for _, w in _IA3D_REFLECTIONS]) * q**2
        else:
            raise KeyError(phase)
        return q, weight

    def intensity(self, phase: str, copolymer: float, oil: float, q) -> np.ndarray:
        """Noiseless, unsmeared ``I(q)`` (cm^-1) of a single phase at a composition (no background)."""
        q = np.asarray(q, dtype=float)
        vf = self.volume_fractions(copolymer, oil)
        s = self.structure(phase, copolymer, oil)
        contrast2 = vf["contrast"] ** 2
        to_cm = 1e8  # A^-1 -> cm^-1
        if phase in ("L1", "L2"):
            # polydisperse spheres (Gauss-Hermite average over a normal radius distribution)
            nodes, weights = np.polynomial.hermite_e.hermegauss(9)
            weights = weights / weights.sum()
            radii = s["radius"] * np.clip(1 + float(self.config["polydispersity"]) * nodes, 0.3, None)
            vol = 4 / 3 * np.pi * radii**3
            p = np.zeros_like(q)
            mean_vol = np.sum(weights * vol)
            for w, r, v in zip(weights, radii, vol):
                p += w * v**2 * _sphere_amplitude(q * r) ** 2
            # I = n <V^2 P> drho^2 S with n = core fraction / <V>
            sq = _percus_yevick(q, s["hard_sphere_radius"], s["hard_sphere_fraction"])
            return to_cm * s["core_fraction"] / mean_vol * contrast2 * p * sq

        f = vf["apolar"]
        invariant = 2 * np.pi**2 * f * (1 - f) * contrast2  # A^-4
        q_hkl, weight = self._peaks(s)
        dw = np.exp(-(q_hkl * float(self.config["debye_waller"])) ** 2)
        weight = weight * dw
        widths = 2 * np.pi / float(self.config["grain_size"]) + float(self.config["lattice_disorder"]) * q_hkl
        bragg = np.zeros_like(q)
        for qk, wk, sk in zip(q_hkl, weight, widths):
            bragg += wk * np.exp(-0.5 * ((q - qk) / sk) ** 2) / (np.sqrt(2 * np.pi) * sk)
        bragg /= np.maximum(q, 1e-6) ** 2
        # integral of I q^2 dq of each Gaussian is its weight: normalise to the Bragg share of the invariant
        frac_bragg = float(self.config["bragg_fraction"])
        bragg *= frac_bragg * invariant / max(weight.sum(), 1e-300)

        # diffuse domain scattering carries the rest of the invariant
        q_fine = np.geomspace(1e-4, 2.0, 4000)
        norm = np.trapezoid(self._diffuse(s, q_fine, q_hkl[0]) * q_fine**2, q_fine)
        diffuse = self._diffuse(s, q, q_hkl[0]) * (1 - frac_bragg) * invariant / max(norm, 1e-300)

        porod = 2 * np.pi * contrast2 * float(self.config["grain_boundary_area"]) / np.maximum(q, 1e-6) ** 4
        return to_cm * (bragg + diffuse + porod)

    @staticmethod
    def _diffuse(s: dict, q, q_first: float):
        """Unnormalised diffuse scattering of the domains of an ordered phase.

        Domain form factor (sheet, cylinder cross-section, sphere; a film of thickness a/8 for the
        bicontinuous cubics), suppressed below the first reflection where an ordered phase is
        nearly incompressible.
        """
        q = np.maximum(np.asarray(q, dtype=float), 1e-6)
        phase = s["phase"]
        if phase == "La":
            d = np.sinc(q * s["thickness"] / 2 / np.pi) ** 2 / q**2
        elif phase in ("H1", "H2"):
            d = _cylinder_amplitude(q * s["radius"]) ** 2 / q
        elif phase in ("I1", "I2"):
            d = _sphere_amplitude(q * s["radius"]) ** 2
        else:
            d = np.sinc(q * s["a"] / 16 / np.pi) ** 2 / q**2
        return d * (1 - np.exp(-((q / q_first) ** 4)))

    def background(self, copolymer: float, oil: float) -> float:
        """Flat incoherent background (cm^-1), dominated by the hydrogenous copolymer and oil."""
        vf = self.volume_fractions(copolymer, oil)
        b = self.config["incoherent_background"]
        return b["water"] * vf["phi_water"] + b["hydrogenous"] * (vf["phi_copolymer"] + vf["phi_oil"])

    def model(self, composition, q) -> tuple[np.ndarray, str, list]:
        """Noiseless, unsmeared ``I(q)`` (cm^-1) at one composition, its label and the coexisting phases."""
        composition = self._check(composition)[0]
        q = np.asarray(q, dtype=float)
        parts = self.coexisting(composition)
        label = parts[0][0] if len(parts) == 1 else self.multiphase_label
        total = np.zeros_like(q)
        for name, fraction, comp in parts:
            total += fraction * self.intensity(name, comp[0], comp[1], q)
        if len(parts) > 1:
            # macroscopic domains of the coexisting phases: Porod law with the contrast between them
            sld = [self.volume_fractions(c[0], c[1])["mean_sld"] for _, _, c in parts]
            fa = parts[0][1]
            surface = 3 * fa * (1 - fa) / float(self.config["dispersion_domain_size"])
            total += 1e8 * 2 * np.pi * (sld[0] - sld[1]) ** 2 * surface / np.maximum(q, 1e-6) ** 4
        total += self.background(*composition)
        return total, label, parts

    def _smeared(self, composition, sasdata: dict, n_nodes: int = 21):
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
        q_eval = sasdata["q"][:, None] + sasdata["dq"][:, None] * nodes[None, :]
        # the Gaussian kernel is truncated at half the nominal q (no scattering vectors near zero)
        w = np.where(q_eval > 0.5 * sasdata["q"][:, None], weights[None, :], 0.0)
        w = w / w.sum(1, keepdims=True)
        q_eval = np.maximum(q_eval, 0.5 * sasdata["q"][:, None])
        I, label, parts = self.model(composition, q_eval.ravel())
        return (I.reshape(q_eval.shape) * w).sum(1), label, parts

    def measure(self, parameters) -> xr.Dataset:
        """Measure ``(copolymer, oil)`` rows (mass fractions; water is the balance).

        Returns
        -------
        xarray.Dataset
            ``composition`` (sample, component), ``water`` (sample); ``I``, ``I_noiseless``, ``dI`` (sample, q)
            in cm^-1; ground truth ``labels`` (single-phase name or ``"D"``), ``coexisting`` (e.g.
            ``"La+H1"``) and ``q_star`` (position of the first reflection / correlation peak of the
            majority phase, A^-1) over sample.
        """
        if not self.reference_data:
            raise ValueError("add a reference configuration before measuring")
        points = self._check(parameters)
        noise = float(self.config["noise"])
        stitch = float(self.config["stitch_error"])
        self.status_txt = f"Measuring {len(points)} samples"
        rows_I, rows_I0, rows_dI, labels, coexist, q_star = [], [], [], [], [], []
        segments = self.segments
        order = np.argsort(np.concatenate([s["q"] for s in segments]), kind="stable")
        for point in points:
            parts_I, parts_I0, parts_dI = [], [], []
            for sasdata in segments:
                I0, label, parts = self._smeared(point, sasdata)
                dI = sasdata["dI"] * np.sqrt(np.maximum(I0, 1e-12) / np.maximum(sasdata["I"], 1e-12))
                if noise > 0:
                    dI = noise * dI
                    scale = 1.0 + stitch * self._rng.normal()
                    I = scale * I0 + self._rng.normal(size=I0.shape) * dI
                else:
                    I = I0.copy()
                parts_I.append(I)
                parts_I0.append(I0)
                parts_dI.append(dI)
            rows_I.append(np.concatenate(parts_I)[order])
            rows_I0.append(np.concatenate(parts_I0)[order])
            rows_dI.append(np.concatenate(parts_dI)[order])
            labels.append(label)
            coexist.append("+".join(name for name, _, _ in parts))
            major = max(parts, key=lambda p: p[1])
            q_star.append(self.structure(major[0], *major[2])["q_star"])
        self.status_txt = "Idle"
        return xr.Dataset(
            data_vars={
                "composition": (("sample", "component"), points),
                "water": (("sample",), self.water(points)),
                "I": (("sample", "q"), np.stack(rows_I), {"units": "cm^-1"}),
                "I_noiseless": (("sample", "q"), np.stack(rows_I0), {"units": "cm^-1"}),
                "dI": (("sample", "q"), np.stack(rows_dI), {"units": "cm^-1"}),
                "labels": (("sample",), np.asarray(labels, dtype=str)),
                "coexisting": (("sample",), np.asarray(coexist, dtype=str)),
                "q_star": (("sample",), np.asarray(q_star), {"units": "A^-1"}),
            },
            coords={
                "sample": np.arange(len(points)),
                "component": list(self.components),
                "q": (("q",), np.concatenate([s["q"] for s in segments])[order], {"units": "A^-1"}),
                "dq": (("q",), np.concatenate([s["dq"] for s in segments])[order],
                       {"units": "A^-1", "description": "Gaussian q-resolution (s.d.)"}),
                "config": (("q",), np.concatenate([s["config"] for s in segments])[order],
                           {"description": "index of the reference configuration of every point"}),
            },
            attrs={"components": list(self.components), "components_dim": "component", "labels": "labels",
                   "composition_units": "mass fraction (water = 1 - copolymer - oil)"},
        )

    def expose(self, copolymer: float, oil: float) -> xr.Dataset:
        """Measure one composition and return it without the ``sample`` dimension."""
        return self.measure([[float(copolymer), float(oil)]]).isel(sample=0, drop=True)

    def status(self) -> list[str]:
        return [
            self.status_txt,
            f"Phases loaded={len(self.boundaries)}",
            f"Configurations loaded={len(self.reference_data)}",
            f"Noise Level={self.config['noise']}",
        ]

import subprocess
import sys
import textwrap

import numpy as np
import xarray as xr
import pytest

from AFL.double_agent.virtual_instruments import GaussianVirtualInstrument, ParabolicPhaseMap


def test_gaussian_virtual_instrument_measures_batches(tmp_path):
    instrument = GaussianVirtualInstrument(afl_home=tmp_path)
    result = instrument.measure([[0.25, 0.05], [0.75, 0.10]])

    assert result["parameters"].dims == ("sample", "component")
    assert result["spectrum"].dims == ("sample", "wavelength")
    assert result["spectrum"].shape == (2, 201)
    np.testing.assert_array_equal(result["component"], ["mu", "sigma"])
    first_peak = result["spectrum"].isel(sample=0).argmax(dim="wavelength")
    second_peak = result["spectrum"].isel(sample=1).argmax(dim="wavelength")
    assert result["wavelength"].isel(wavelength=first_peak).item() == pytest.approx(0.25)
    assert result["wavelength"].isel(wavelength=second_peak).item() == pytest.approx(0.75)


@pytest.mark.parametrize(
    "parameters, message",
    [
        ([0.5], "shape"),
        ([[np.nan, 0.1]], "finite"),
        ([[0.5, 0.0]], "greater than zero"),
    ],
)
def test_gaussian_virtual_instrument_rejects_invalid_parameters(tmp_path, parameters, message):
    instrument = GaussianVirtualInstrument(afl_home=tmp_path)
    with pytest.raises(ValueError, match=message):
        instrument.measure(parameters)


def test_gaussian_virtual_instrument_works_without_afl_automation(tmp_path):
    script = textwrap.dedent(
        f"""
        import importlib.abc
        import pathlib
        import sys

        class BlockAutomation(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "AFL.automation" or fullname.startswith("AFL.automation."):
                    raise ModuleNotFoundError(
                        f"No module named {{fullname!r}}", name=fullname
                    )
                return None

        for module_name in list(sys.modules):
            if module_name == "AFL.automation" or module_name.startswith("AFL.automation."):
                del sys.modules[module_name]
        sys.meta_path.insert(0, BlockAutomation())

        from AFL.double_agent.virtual_instruments import GaussianVirtualInstrument

        instrument = GaussianVirtualInstrument(afl_home=pathlib.Path({str(tmp_path)!r}))
        result = instrument.measure([[0.5, 0.1]])
        assert result["spectrum"].shape == (1, 201)
        assert instrument.status() == ["Idle"]
        """
    )

    subprocess.run([sys.executable, "-c", script], check=True)


def _count_peaks(curve):
    return int((np.diff(np.sign(np.diff(curve))) < 0).sum())


def test_parabolic_phase_map_measures_any_composition(tmp_path):
    instrument = ParabolicPhaseMap(afl_home=tmp_path)
    compositions = np.random.default_rng(0).random((50, 2))
    result = instrument.measure(compositions)

    assert result["composition"].dims == ("sample", "component")
    assert result["measurement"].dims == ("sample", "t")
    assert result["measurement"].shape == (50, 100)
    np.testing.assert_array_equal(result["component"], ["x", "y"])
    np.testing.assert_allclose(result["t"], np.linspace(0, 1, 100))
    np.testing.assert_allclose(result["composition"], compositions)
    # phase p has p peaks
    peaks = [_count_peaks(curve) for curve in result["measurement"].values]
    np.testing.assert_array_equal(peaks, result["ground_truth_labels"])


def test_parabolic_phase_map_design_space_is_unit_square(tmp_path):
    instrument = ParabolicPhaseMap(afl_home=tmp_path)
    assert instrument.DESIGN_SPACE == {"x": (0.0, 1.0), "y": (0.0, 1.0)}
    assert instrument.components == ["x", "y"]
    assert instrument.config["component_limits"] == {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    instrument.measure([[0.0, 0.0], [1.0, 1.0]])  # corners are inside


@pytest.mark.parametrize(
    "compositions,message",
    [
        ([[1.2, 0.5]], "design space"),
        ([[0.5, -0.1]], "design space"),
        ([[0.5, 0.5, 0.5]], "shape"),
        ([[np.nan, 0.5]], "finite"),
    ],
)
def test_parabolic_phase_map_rejects_invalid_compositions(tmp_path, compositions, message):
    with pytest.raises(ValueError, match=message):
        ParabolicPhaseMap(afl_home=tmp_path).measure(compositions)


def test_parabolic_phase_map_labels(tmp_path):
    instrument = ParabolicPhaseMap(afl_home=tmp_path)
    points = np.array([[0.5, 0.95], [0.5, 0.05], [0.5, 0.5], [1.0, 0.97], [1.0, 0.08]])
    np.testing.assert_array_equal(instrument.phase_labels(points), [1, 2, 3, 1, 2])
    assert instrument.label_for([0.5, 0.5]) == (3, True)

    # 12x12 grid of the autophasemap example
    x = np.linspace(0, 1, 12)
    grid = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    _, counts = np.unique(instrument.phase_labels(grid), return_counts=True)
    np.testing.assert_array_equal(counts, [56, 55, 33])


def test_parabolic_phase_map_is_seeded_and_draws_new_curves(tmp_path):
    points = [[0.3, 0.9], [0.7, 0.2]]
    a = ParabolicPhaseMap(afl_home=tmp_path).measure(points)
    b = ParabolicPhaseMap(afl_home=tmp_path).measure(points)
    xr.testing.assert_equal(a, b)  # same seed, same measurements

    other = ParabolicPhaseMap(overrides={"random_seed": 1}, afl_home=tmp_path).measure(points)
    assert not np.allclose(a["measurement"], other["measurement"])

    instrument = ParabolicPhaseMap(afl_home=tmp_path)
    first = instrument.measure([[0.3, 0.9]])["measurement"].values
    second = instrument.measure([[0.3, 0.9]])["measurement"].values
    assert not np.allclose(first, second)  # every measurement draws a new warping


def test_parabolic_phase_map_noise_and_domain_size(tmp_path):
    clean = ParabolicPhaseMap(overrides={"n_domain": 40}, afl_home=tmp_path).measure([[0.5, 0.5]])
    noisy = ParabolicPhaseMap(overrides={"n_domain": 40, "noise": 0.05}, afl_home=tmp_path).measure(
        [[0.5, 0.5]]
    )
    assert clean["measurement"].shape == (1, 40)
    residual = noisy["measurement"].values - clean["measurement"].values
    assert 0.02 < residual.std() < 0.1


def test_parabolic_phase_map_ground_truth_for_benchmarking(tmp_path):
    from AFL.double_agent.benchmarking import virtual_instrument_labels

    instrument = ParabolicPhaseMap(afl_home=tmp_path)
    X = np.random.default_rng(1).random((200, 2))
    np.testing.assert_array_equal(virtual_instrument_labels(instrument, X), instrument.phase_labels(X))


@pytest.fixture(scope="module")
def sas_instrument(tmp_path_factory):
    pytest.importorskip("alphashape")
    pytest.importorskip("trimesh")
    pytest.importorskip("sasmodels")
    from AFL.double_agent.virtual_instruments import ProteinGlycerolTemperaturePhaseMap

    # AFL-automation's Driver persists config between runs, so pin the values we rely on.
    overrides = {k: ProteinGlycerolTemperaturePhaseMap.defaults[k] for k in
                 ["noise", "random_seed", "fast_locate", "locate_tolerance", "hull_tracing_ratio"]}
    return ProteinGlycerolTemperaturePhaseMap(overrides=overrides, afl_home=tmp_path_factory.mktemp("afl"))


def test_virtual_sas_instrument_setup(sas_instrument):
    from AFL.double_agent.virtual_instruments import VirtualSASInstrument

    assert isinstance(sas_instrument, VirtualSASInstrument)
    assert sas_instrument.components == ["protein", "temperature", "glycerol"]
    assert set(sas_instrument.hulls) == {"0", "1", "2"}
    assert len(sas_instrument.reference_data) == 3
    assert set(sas_instrument.sasmodels) == {"0", "1", "2"}


def test_virtual_sas_instrument_measures_batches(sas_instrument):
    result = sas_instrument.measure(protein=20.0, glycerol=5.0, temperatures=[20.0, 5.0], batch_id=3)
    assert result["I"].dims == ("sample", "q")
    assert result["I"].shape[0] == 2
    assert result["I"].shape[1] == len(result["q"])
    assert np.all(np.diff(result["q"].values) >= 0)
    assert np.isfinite(result["I"].values).all()
    assert set(result["phases"].values.tolist()) <= {0, 1, 2}
    np.testing.assert_array_equal(result["ds_dim"], ["protein", "temperature", "glycerol"])
    np.testing.assert_array_equal(result["component"], ["protein", "glycerol"])
    np.testing.assert_array_equal(result["design_space"].sel(ds_dim="temperature"), [20.0, 5.0])
    np.testing.assert_array_equal(result["composition"].values, [[20.0, 5.0], [20.0, 5.0]])
    assert result["batch_sample_id"].values.tolist() == [3, 3]
    assert "sample" not in result.coords  # concatenable along "sample"
    # noiseless by default
    np.testing.assert_allclose(result["I"].values, result["I_noiseless"].values)


def test_virtual_sas_instrument_reproduces_boundary_labels(sas_instrument):
    """Points of the boundary dataset are mostly located in their own phase.

    Agreement is not perfect by design: ``fast_locate`` accepts the first hull within
    ``locate_tolerance`` (0.1 in min-max scaled space), so points near a boundary are
    attributed to whichever phase is checked first.
    """
    ds = sas_instrument.boundary_dataset
    comp = ds["composition"].transpose("sample", "component").values
    labels = ds["labels"].values
    rng = np.random.default_rng(0)
    agree = {label: [] for label in ["0", "1", "2"]}
    for label in agree:
        idx = np.flatnonzero(labels == label)
        for i in rng.choice(idx, size=15, replace=False):
            row = comp[i]
            # skip points outside the traced limits
            if not (0.5 <= row[0] <= 75 and 0.5 <= row[1] <= 45 and 0.5 <= row[2] <= 10):
                continue
            found, inside = sas_instrument.label_for(row)
            assert inside
            agree[label].append(found == label)
    assert all(agree["0"])
    assert np.mean(agree["1"]) > 0.5
    assert np.mean(sum(agree.values(), [])) > 0.5


def test_virtual_sas_instrument_simple_expose_interface(sas_instrument):
    ds = sas_instrument.simple_expose({"protein": 30.0, "temperature": 25.0, "glycerol": 4.0})
    assert ds["I"].dims == ("q",)
    assert ds.attrs["labels"] in {"0", "1", "2"}
    int(ds.attrs["labels"])  # must be castable to int
    np.testing.assert_array_equal(ds["component"], ["protein", "temperature", "glycerol"])


def test_virtual_sas_instrument_models_differ_by_phase(sas_instrument):
    curves = {label: sas_instrument.generate(label)[1] for label in ["0", "1", "2"]}
    assert not np.allclose(curves["0"], curves["1"])
    assert not np.allclose(curves["1"], curves["2"])


def test_virtual_sas_instrument_rejects_bad_shapes(sas_instrument):
    with pytest.raises(ValueError, match="finite"):
        sas_instrument.measure(protein=np.nan, glycerol=3.0, temperatures=[2.0])


def test_virtual_sas_instrument_noise_is_reproducible(tmp_path):
    pytest.importorskip("alphashape")
    pytest.importorskip("trimesh")
    from AFL.double_agent.virtual_instruments import ProteinGlycerolTemperaturePhaseMap

    a = ProteinGlycerolTemperaturePhaseMap(overrides={"noise": 0.5, "random_seed": 3}, afl_home=tmp_path)
    b = ProteinGlycerolTemperaturePhaseMap(overrides={"noise": 0.5, "random_seed": 3}, afl_home=tmp_path)
    ra = a.measure(protein=30.0, glycerol=4.0, temperatures=25.0)
    rb = b.measure(protein=30.0, glycerol=4.0, temperatures=25.0)
    np.testing.assert_allclose(ra["I"].values, rb["I"].values)
    assert not np.allclose(ra["I"].values, ra["I_noiseless"].values)
    assert (ra["dI"].values > 0).all()


def test_virtual_sas_base_class_is_dataset_agnostic(tmp_path):
    """The base class starts empty and can be configured manually with any phase map."""
    pytest.importorskip("alphashape")
    pytest.importorskip("trimesh")
    pytest.importorskip("sasmodels")
    from AFL.double_agent.virtual_instruments import ProteinGlycerolTemperaturePhaseMap, VirtualSASInstrument

    for key in ["boundary_dataset", "component_limits", "reference_configurations", "sasview_models"]:
        assert key not in VirtualSASInstrument.defaults
        assert key in ProteinGlycerolTemperaturePhaseMap.defaults

    # pin the dataset keys too: a persisted ~/.afl config from an older run may carry them
    overrides = {
        "noise": 0.0,
        "random_seed": 7,
        "boundary_dataset": None,
        "component_limits": {},
        "reference_configurations": [],
        "sasview_models": {},
    }
    base = VirtualSASInstrument(overrides=overrides, afl_home=tmp_path)
    assert base.boundary_dataset is None
    assert base.hulls == {}
    assert base.reference_data == []
    assert base.sasmodels == {}

    # a three-component toy phase map (hulls are 3D meshes): "a" for x < 0.5, "b" otherwise
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0.0, 1.0, size=(600, 3))
    labels = np.where(xyz[:, 0] < 0.5, "a", "b")
    ds = xr.Dataset(
        {"composition": (("sample", "component"), xyz), "labels": (("sample",), labels)},
        coords={"component": ["x", "y", "z"]},
        attrs={"components": "composition", "components_dim": "component", "labels": "labels"},
    )
    base.load_boundary_dataset(ds)
    base.trace_boundaries(hull_tracing_ratio=0.25)
    base.add_configuration_from_file("SANS/med_q.ABS")
    base.add_sasview_model("a", "power_law", {"scale": 1e-7, "background": 1.0, "power": 4.0})
    base.add_sasview_model("b", "sphere", {"scale": 0.5, "background": 1.0, "sld": 1.0, "sld_solvent": 6.0, "radius": 10})

    assert base.components == ["x", "y", "z"]
    assert set(base.hulls) == {"a", "b"}
    result = base.measure([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]])
    assert result["labels"].values.tolist() == ["a", "b"]
    assert result["I"].shape == (2, len(result["q"]))


def test_protein_glycerol_expose_returns_one_sample_without_sample_dim(sas_instrument):
    row = sas_instrument.expose(protein=30.0, glycerol=4.0, temperature=25.0)
    assert "sample" not in row.dims
    assert row["I"].dims == ("q",)
    assert row["design_space"].dims == ("ds_dim",)
    assert row["composition"].dims == ("component",)
    assert row["phases"].ndim == 0
    np.testing.assert_array_equal(
        row["design_space"].sel(ds_dim=["protein", "temperature", "glycerol"]).values, [30.0, 25.0, 4.0]
    )
    full = sas_instrument.measure(30.0, 4.0, [25.0])
    assert int(row["phases"]) == int(full["phases"].isel(sample=0))


# Design space and stratified sampling shared by all virtual instruments
# ---------------------------------------------------------------------------


def test_stratified_grid_places_one_point_per_cell(tmp_path):
    instrument = GaussianVirtualInstrument(afl_home=tmp_path)
    space = instrument.design_space
    assert list(space) == ["mu", "sigma"]

    grid = instrument.stratified_grid((5, 7), seed=3)
    assert grid.shape == (35, 2)
    lo = np.array([b[0] for b in space.values()])
    hi = np.array([b[1] for b in space.values()])
    assert np.all(grid >= lo) and np.all(grid <= hi)
    cells = np.floor((grid - lo) / ((hi - lo) / [5, 7])).astype(int)
    assert len({tuple(c) for c in cells}) == 35

    np.testing.assert_allclose(instrument.stratified_grid(4, seed=1), instrument.stratified_grid({"mu": 4, "sigma": 4}, seed=1))
    centres = instrument.stratified_grid(2, jitter=False)
    np.testing.assert_allclose(centres[0], lo + (hi - lo) / 4)
    np.testing.assert_allclose(centres[-1], hi - (hi - lo) / 4)

    with pytest.raises(ValueError, match="positive"):
        instrument.stratified_grid((0, 3))


def test_sas_design_space_follows_component_limits(sas_instrument):
    space = sas_instrument.design_space
    assert list(space) == sas_instrument.components
    assert space["protein"] == (0.5, 75.0)
    grid = sas_instrument.stratified_grid(3, seed=0)
    assert grid.shape == (27, 3)


# ---------------------------------------------------------------------------
# Cyclic voltammetry of EC' molecular catalysis
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cv_instrument(tmp_path_factory):
    from AFL.double_agent.virtual_instruments import CyclicVoltammetryVirtualInstrument

    overrides = {
        k: CyclicVoltammetryVirtualInstrument.defaults[k]
        for k in ["design_space", "noise", "random_seed", "n_jobs", "E_step", "E_start", "E_switch"]
    }
    return CyclicVoltammetryVirtualInstrument(overrides=overrides, afl_home=tmp_path_factory.mktemp("afl"))


def test_cv_reproduces_limiting_behaviour(cv_instrument):
    # no catalysis: reversible wave, psi_p = 0.4463 at E_p - E0 = -28.5 mV
    potential, psi, _ = cv_instrument.simulate(0.0, -8.0)
    forward = slice(0, (potential.size - 1) // 2 + 1)
    peak = np.argmax(psi[forward])
    assert psi[peak] == pytest.approx(0.4463, rel=2e-3)
    assert potential[peak] == pytest.approx(-0.0285, abs=1.5e-3)

    # pure kinetic conditions without substrate consumption: plateau sqrt(lambda * gamma)
    potential, psi, surface = cv_instrument.simulate(4.0, -1.0)
    assert psi[(potential.size - 1) // 2] == pytest.approx(np.sqrt(1e3), rel=0.02)
    assert surface.min() > 0.95

    # total catalysis: substrate exhausted at the electrode by a catalytic peak ahead of E0
    # (the catalyst alone carries psi < 0.02 at E - E0 > +0.05 V)
    potential, psi, surface = cv_instrument.simulate(0.0, 4.0)
    forward = np.arange(potential.size) <= (potential.size - 1) // 2
    assert surface.min() < 1e-3
    assert psi[forward & (potential > 0.05)].max() > 0.3


def test_cv_instrument_measures_stratified_grid(cv_instrument):
    assert cv_instrument.design_space == {"log_gamma": (-1.0, 4.0), "log_lambda": (-3.0, 4.0)}
    grid = cv_instrument.stratified_grid(2, seed=0)
    result = cv_instrument.measure(grid)

    assert result["current"].dims == ("sample", "step")
    assert result["current"].shape[0] == 4
    np.testing.assert_array_equal(result["component"], ["log_gamma", "log_lambda"])
    np.testing.assert_array_equal(result["composition"].values, grid)
    assert np.isfinite(result["current"].values).all()
    np.testing.assert_allclose(np.abs(result["current_normalized"]).max("step"), 1.0)
    np.testing.assert_allclose(result["current"].values, result["current_noiseless"].values)
    assert result["potential"].values[0] == pytest.approx(0.40)
    assert result["potential"].min() == pytest.approx(-0.25)
    assert set(np.unique(result["scan"].values)) == {"forward", "reverse"}

    single = cv_instrument.expose(*grid[0])
    assert "sample" not in single.dims
    np.testing.assert_allclose(single["current"].values, result["current"].isel(sample=0).values)


def test_cv_instrument_rejects_invalid_parameters(cv_instrument):
    with pytest.raises(ValueError, match="shape"):
        cv_instrument.measure([0.5])
    with pytest.raises(ValueError, match="finite"):
        cv_instrument.measure([[np.nan, 0.0]])


def test_cv_design_point():
    from AFL.double_agent.virtual_instruments import CyclicVoltammetryVirtualInstrument

    log_gamma, log_lambda = CyclicVoltammetryVirtualInstrument.design_point(
        k=1e4, catalyst_concentration=1e-3, substrate_concentration=1e-1, scan_rate=0.1, temperature=298.15
    )
    assert log_gamma == pytest.approx(2.0)
    assert log_lambda == pytest.approx(np.log10(0.025693 * 10 / 0.1), abs=1e-4)


# ---------------------------------------------------------------------------
# Block copolymer / water / oil lyotropic phase map
# ---------------------------------------------------------------------------

# toy boundaries in (copolymer, oil) mass fractions: a lamellar and a normal hexagonal region
TOY_BOUNDARIES = {
    "phases": {
        "La": [[[0.60, 0.00], [0.90, 0.00], [0.60, 0.30]]],
        "H1": [[[0.30, 0.00], [0.50, 0.00], [0.30, 0.10]]],
    }
}


@pytest.fixture(scope="module")
def copolymer_instrument(tmp_path_factory):
    from AFL.double_agent.virtual_instruments import BlockCopolymerWaterOilPhaseMap

    return BlockCopolymerWaterOilPhaseMap(
        overrides={"phase_boundaries": TOY_BOUNDARIES, "noise": 0.0},
        afl_home=tmp_path_factory.mktemp("afl"),
    )


def test_copolymer_phase_lookup_and_dispersions(copolymer_instrument):
    labels = copolymer_instrument.phase([[0.65, 0.05], [0.35, 0.02], [0.10, 0.10]])
    assert labels.tolist() == ["La", "H1", "D"]

    parts = copolymer_instrument.coexisting([0.55, 0.05])  # between H1 and La
    assert {p[0] for p in parts} == {"La", "H1"}
    assert sum(p[1] for p in parts) == pytest.approx(1.0)
    for name, _, comp in parts:
        assert copolymer_instrument.phase(comp[None])[0] == name  # each coexisting phase sits in its region

    with pytest.raises(ValueError, match="copolymer \\+ oil <= 1"):
        copolymer_instrument.phase([[0.8, 0.4]])
    with pytest.raises(ValueError, match="shape"):
        copolymer_instrument.phase([[0.1, 0.1, 0.8]])


def test_copolymer_lamellar_peaks_follow_space_filling(copolymer_instrument):
    point = np.array([[0.70, 0.10]])
    ds = copolymer_instrument.measure(point)
    assert ds["labels"].item() == "La" and ds["coexisting"].item() == "La"

    s = copolymer_instrument.structure("La", 0.70, 0.10)
    vf = copolymer_instrument.volume_fractions(0.70, 0.10)
    expected_d = copolymer_instrument.config["copolymer_volume"] / (s["interfacial_area"] * vf["phi_copolymer"])
    assert s["d"] == pytest.approx(expected_d)
    assert ds["q_star"].item() == pytest.approx(2 * np.pi / s["d"])

    # the strongest feature of the unsmeared pattern beyond the low-q upturn is the first Bragg order
    q = np.linspace(0.02, 0.3, 4000)
    I = copolymer_instrument.intensity("La", 0.70, 0.10, q)
    assert q[np.argmax(I)] == pytest.approx(s["q_star"], rel=0.02)
    # measured (smeared) data peak near q* as well
    measured = ds["I_noiseless"].isel(sample=0)
    window = measured.where((ds.q > 0.02) & (ds.q < 0.3), drop=True)
    assert window.q[window.argmax()].item() == pytest.approx(s["q_star"], rel=0.06)

    # dilution swells the lamellae: less copolymer, larger spacing
    assert copolymer_instrument.structure("La", 0.62, 0.0)["d"] > copolymer_instrument.structure("La", 0.85, 0.0)["d"]


def test_copolymer_hexagonal_reflections_are_at_one_sqrt3_two(copolymer_instrument):
    s = copolymer_instrument.structure("H1", 0.40, 0.02)
    q_hkl, weights = copolymer_instrument._peaks(s)
    np.testing.assert_allclose(q_hkl[:3] / q_hkl[0], [1.0, np.sqrt(3), 2.0])
    assert np.all(weights >= 0)


def test_copolymer_measure_noise_and_grid(copolymer_instrument, tmp_path):
    from AFL.double_agent.virtual_instruments import BlockCopolymerWaterOilPhaseMap

    noisy = BlockCopolymerWaterOilPhaseMap(
        overrides={"phase_boundaries": TOY_BOUNDARIES, "noise": 1.0, "random_seed": 3}, afl_home=tmp_path
    )
    points = [[0.65, 0.05], [0.10, 0.10]]
    ds = noisy.measure(points)
    assert ds["I"].dims == ("sample", "q") and ds["I"].shape[0] == 2
    assert np.all(ds["dI"] > 0)
    assert not np.allclose(ds["I"], ds["I_noiseless"])
    np.testing.assert_allclose(ds["water"], [0.30, 0.80])
    assert ds["labels"].values.tolist() == ["La", "D"]

    grid = copolymer_instrument.stratified_grid(4, seed=0)
    assert grid.shape == (16, 2)
    assert np.all(grid >= 0) and np.all(grid.sum(1) <= 1)
    centroids = copolymer_instrument.stratified_grid(2, jitter=False)
    assert centroids.shape == (4, 2)
    np.testing.assert_allclose(np.sort(centroids.sum(1)), [1 / 3, 2 / 3, 5 / 6, 5 / 6])
    assert copolymer_instrument.simplex_grid(0.5).shape == (6, 2)


def test_copolymer_configurations_are_stitched_without_overlap(copolymer_instrument):
    ds = copolymer_instrument.measure([[0.65, 0.05]])
    q, config = ds["q"].values, ds["config"].values
    assert np.all(np.diff(q) > 0)
    # one contiguous block per configuration: overlapping points no longer interleave
    assert int((config[1:] != config[:-1]).sum()) == len(copolymer_instrument.reference_data) - 1
    assert np.all(ds["dq"].values > 0)


def test_copolymer_defaults_to_packaged_p84_boundaries(tmp_path):
    from AFL.double_agent.virtual_instruments import BlockCopolymerWaterOilPhaseMap

    instrument = BlockCopolymerWaterOilPhaseMap(overrides={"noise": 0.0}, afl_home=tmp_path)
    assert instrument.phases == list(BlockCopolymerWaterOilPhaseMap.single_phases)
    assert "P84" in instrument.boundary_metadata["system"]
    labels = instrument.phase([[0.10, 0.01], [0.36, 0.005], [0.50, 0.005], [0.75, 0.05], [0.30, 0.30]])
    assert list(labels) == ["L1", "I1", "H1", "La", "D"]
    # every region carries area, including the narrow cubic V1
    for name, geometry in instrument.boundaries.items():
        point = geometry.representative_point().coords[0]
        assert instrument.phase([point])[0] == name

    empty = BlockCopolymerWaterOilPhaseMap(overrides={"phase_boundaries": None}, afl_home=tmp_path)
    assert empty.boundaries == {}
    with pytest.raises(FileNotFoundError):
        BlockCopolymerWaterOilPhaseMap(overrides={"phase_boundaries": "no_such_boundaries"}, afl_home=tmp_path)


@pytest.mark.parametrize(
    "module, name",
    [
        ("gaussian", "GaussianVirtualInstrument"),
        ("parabolic_phase_map", "ParabolicPhaseMap"),
        ("virtual_sas", "VirtualSASInstrument"),
        ("protein_glycerol_temperature", "ProteinGlycerolTemperaturePhaseMap"),
        ("cyclic_voltammetry", "CyclicVoltammetryVirtualInstrument"),
        ("block_copolymer", "BlockCopolymerWaterOilPhaseMap"),
    ],
)
def test_each_instrument_is_importable_from_its_own_module(module, name):
    import importlib

    import AFL.double_agent.virtual_instruments as package

    cls = getattr(importlib.import_module(f"AFL.double_agent.virtual_instruments.{module}"), name)
    assert cls is getattr(package, name)
    assert cls.__module__ == f"AFL.double_agent.virtual_instruments.{module}"


def test_legacy_virtual_instruments_module_reexports_the_package():
    import importlib

    import AFL.double_agent.virtual_instruments as package

    sys.modules.pop("AFL.double_agent.VirtualInstruments", None)
    with pytest.warns(DeprecationWarning, match="virtual_instruments"):
        legacy = importlib.import_module("AFL.double_agent.VirtualInstruments")
    for name in package.__all__:
        assert getattr(legacy, name) is getattr(package, name)

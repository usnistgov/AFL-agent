# Example Datasets for AFL-agent

This directory contains example datasets used by the AFL-agent library. These datasets are automatically loaded when using the `AFL.double_agent.datasets` module.

## Available Datasets

Currently, the following datasets are available:

- `example_dataset.nc`: A synthetic dataset with compositions, measurements, and ground truth labels.
- `bioformulation_phase_boundaries.nc`: Labelled protein/temperature/glycerol phase diagram (15625 grid
  points, labels 0 = solid-liquid, 1 = single phase, 2 = liquid-liquid) used by
  `AFL.double_agent.virtual_instruments.ProteinGlycerolTemperaturePhaseMap` (a `VirtualSASInstrument`
  subclass) to trace phase boundaries.
- `p84_water_xylene_25C_phase_boundaries.json`: Single-phase regions (L1, I1, H1, V1, La, V2, H2, I2, L2)
  of Pluronic P84 / D2O / p-xylene at 25 C as polygons in (copolymer, oil) mass fractions, digitized from
  Alexandridis, Olsson & Lindman, Langmuir 1998, 14, 2627, Fig. 11. Default `phase_boundaries` of
  `AFL.double_agent.virtual_instruments.BlockCopolymerWaterOilPhaseMap`.
- `SANS/{low,med,high}_q.ABS`: NIST SANS reference configurations (q, I, dI, dq) that set the q-grid and
  uncertainties of the spectra produced by `ProteinGlycerolTemperaturePhaseMap`.

## Usage

You can access these datasets using the datasets module:

```python
from AFL.double_agent.datasets import example_dataset1, list_datasets, load_dataset

# Load the example dataset
ds = example_dataset1()

# List all available datasets
available_datasets = list_datasets()
print(available_datasets)

# Load a dataset by name
ds = load_dataset("example_dataset")

# Print information about the dataset
print(f"Dataset dimensions: {dict(ds.sizes)}")
print(f"Dataset variables: {list(ds.data_vars)}")
print(f"Dataset coordinates: {list(ds.coords)}")
```

## Adding New Datasets

To add new datasets to the package:

1. Add the NetCDF (.nc) file to this directory
2. Update the `AFL/double_agent/datasets/__init__.py` file to include a function to load the new dataset
3. Update the documentation in `docs/source/tutorials/using_datasets.rst` 
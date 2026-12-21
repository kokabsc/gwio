# Getting started

Every loader works the same way: build it from its settings, call `load()`, and get
NumPy arrays back. The settings are validated when the loader is built, so a
misspelled field or a missing file fails before anything is read.

The examples here run as written. They use {py:mod}`gwio.synthetic` to write small
files in the released layouts, so that nothing has to be downloaded; with real data,
point `file` and `pattern` at the released files and leave the rest as it is.

```python
from gwio.synthetic import write_gwtc_event, write_lvk_injections

write_lvk_injections("injections.hdf5", n=5000, seed=0)
for i, event in enumerate(["GW150914", "GW190521_074359", "GW200115_042309"]):
    write_gwtc_event(
        f"IGWN-GWTC3p0-v1-{event}_PEDataRelease.h5", n=800 + 200 * i, seed=i
    )
```

## An injection campaign

{py:class}`~gwio.LVKInjectionLoader` reads an LVK sensitivity-estimate file. Name the
parameters you want, in the order you want them:

```python
import gwio

loader = gwio.LVKInjectionLoader(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
)
injections = loader.load()
print(injections)
```

What comes back is an {py:class}`~gwio.InjectionSet`:

```python
injections.samples  # (n_found, 3) float64, columns as named above
injections["mass_ratio"]  # one column, by name
injections.total_generated  # how many injections the campaign drew
injections.analysis_time_yr  # the observing time, in years
injections.metadata  # the detection criteria used, row counts, notes
```

Three things were decided by defaults, and each is a setting:

- **Which injections were found.** By default, those whose inverse false-alarm rate
  is above one year in any pipeline. See
  [the detection settings](configuration.md#which-injections-were-found).
- **Derived parameters.** The file holds source-frame component masses, redshift and
  Cartesian spins. `mass_ratio` was computed from them, as detector-frame masses,
  chirp masses, the luminosity distance, spin magnitudes and tilts, aligned
  components and `chi_eff` would be.
- **No draw density.** None was asked for, so `injections.log_draw_prior` is `None`.

A selection-effects estimate needs the density the injections were drawn from. Ask
for it with `draw_prior`, and it arrives over the parameters you named, Jacobians
included:

```python
injections = gwio.LVKInjectionLoader(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    draw_prior={},
    cuts={"redshift": [None, 1.0]},
).load()

injections.log_draw_prior  # (n_kept,) log density over...
injections.draw_prior_parameters  # ...('mass_1_source', 'mass_ratio', 'redshift')
injections.metadata["notes"]  # every assumption that went into it
```

## A GWTC catalogue

{py:class}`~gwio.GWTCLoader` reads parameter-estimation releases, one HDF5 file per
event. Give the files, or a glob that matches them:

```python
loader = gwio.GWTCLoader(
    pattern="IGWN-GWTC3p0-v1-*_PEDataRelease.h5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    max_samples=1000,
)
catalog = loader.load()
print(catalog)
print(catalog.names)
```

A {py:class}`~gwio.Catalog` is a sequence of events, indexed by position or by name.
Each is an {py:class}`~gwio.EventPosterior`:

```python
event = catalog["GW150914"]
event.samples  # (n_samples, 3) float64
event["redshift"]  # one column, by name
event.log_prior  # None: no prior was configured
event.metadata  # which file and dataset, and how many samples it held

for event in catalog:
    print(event.name, len(event))
```

One event can be read without the rest:

```python
event = loader.load_event("GW190521_074359")
```

Or, when one file is all there is, by a loader of its own, whose `load()` returns the
event and not a catalogue:

```python
event = gwio.GWTCEventLoader(
    file="IGWN-GWTC3p0-v1-GW190521_074359_PEDataRelease.h5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
).load()
```

Events do not hold the same number of samples. They are kept as they are until you
ask for rectangular arrays, and then the padding is `nan` and a mask says where it
is:

```python
stacked = catalog.stack()
stacked.samples.shape  # (n_events, max_samples, n_parameters)
stacked.mask.shape  # (n_events, max_samples), True where a sample is real
```

To have the prior the samples were drawn under evaluated beside them, configure it:

```python
catalog = gwio.GWTCLoader(
    pattern="IGWN-GWTC3p0-v1-*_PEDataRelease.h5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    prior={"mass": "flat-detector-components", "distance": "euclidean"},
).load()

catalog["GW150914"].log_prior  # (n_samples,) log prior over the three parameters
```

[Priors](priors.md) says exactly what that number is.

## From a JSON file

Either loader can be built from a file of its settings, which is how a study states
its data once:

```python
config = gwio.GWTCConfig(
    pattern="IGWN-GWTC3p0-v1-*_PEDataRelease.h5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
)
config.to_json("catalog.json")

catalog = gwio.GWTCLoader.from_json("catalog.json").load()
```

[Configuration](configuration.md) covers the files in full.

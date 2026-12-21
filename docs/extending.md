# Extending the loaders

A new file format is a subclass that says how its file is opened. Everything else,
from validation to prior handling, is inherited, and no existing module is edited.

## The architecture

A loader is two objects:

- a **configuration**, a Pydantic model that describes the data and holds no logic;
- a **loader**, which holds the configuration as `self.config` and reads.

They are arranged in three levels:

| Level | Loader | Configuration | What it provides |
|---|---|---|---|
| Base | {py:class}`~gwio.Loader` | {py:class}`~gwio.LoaderConfig` | construction, `from_json` |
| Category | {py:class}`~gwio.InjectionLoader`, {py:class}`~gwio.CatalogLoader` | {py:class}`~gwio.InjectionConfig`, {py:class}`~gwio.CatalogConfig` | `load()` as a fixed pipeline over a few hooks, and the settings every loader of the category shares |
| Format | {py:class}`~gwio.LVKInjectionLoader`, {py:class}`~gwio.GWTCLoader` | {py:class}`~gwio.LVKInjectionConfig`, {py:class}`~gwio.GWTCConfig` | the hooks: where the file is and how it is laid out |

The category level is where the work is. `InjectionLoader.load()` decides which
injections were found, computes derived parameters, carries the draw density,
handles non-finite rows and applies cuts. `CatalogLoader.load()` reads each event,
thins it, evaluates the prior and resamples. A format supplies a
{py:class}`~gwio.Table`, which is named columns of one length, and the pipeline does
the rest. The same helpers serve both categories, so a rule such as "non-finite rows
are refused or dropped, never kept" is written once.

A custom loader therefore subclasses a **category**, not the base, unless what it
loads is neither injections nor a catalogue.

## A custom injection loader

Suppose a campaign is stored as a CSV of the injections that were recovered, with
its own column names:

```python
from pathlib import Path

Path("found.csv").write_text(
    "m1,m2,z,pdraw,snr\n30,20,0.10,0.50,12\n40,10,0.20,0.25,9\n50,25,0.30,0.10,15\n"
)
```

The configuration subclasses {py:class}`~gwio.InjectionConfig` and adds the fields the
format needs:

```python
from pydantic import FilePath

import gwio


class CsvInjectionConfig(gwio.InjectionConfig):
    file: FilePath
    delimiter: str = ","
```

The loader subclasses {py:class}`~gwio.InjectionLoader`, names its configuration,
and implements the one required hook, `open_campaign`: a context manager that yields
a {py:class}`~gwio.Campaign`, which is the table and, where the source states them,
the number of injections drawn and the observing time.

```python
from contextlib import contextmanager

import numpy as np


@gwio.register_loader("csv-injections")
class CsvInjectionLoader(gwio.InjectionLoader[CsvInjectionConfig]):
    config_class = CsvInjectionConfig
    # The file's spelling of the native coordinates.
    default_columns = {"mass_1_source": "m1", "mass_2_source": "m2", "redshift": "z"}

    @contextmanager
    def open_campaign(self):
        data = np.genfromtxt(
            self.config.file, delimiter=self.config.delimiter, names=True
        )
        table = gwio.Table.from_structured(data, where=f"'{self.config.file}'")
        yield gwio.Campaign(table)
```

That is the whole loader. It has every setting of the category, and derived
parameters work because the pipeline computes them from the native columns:

```python
injections = CsvInjectionLoader(
    file="found.csv",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    detection={"ifar_threshold_yr": None, "snr_threshold": 10, "snr_column": "snr"},
    draw_prior={"column": "pdraw", "coordinates": "native"},
    total_generated=1000,
).load()

print(injections["mass_ratio"])
print(injections.log_draw_prior)
```

`open_campaign` is a context manager so that a loader can keep a file open while the
pipeline reads columns from it one at a time, as the HDF5 loaders do; a loader that
reads everything at once just yields.

### The optional hooks

| Hook | Default | Override it to |
|---|---|---|
| `default_columns` | none | map parameter names to the file's column names |
| `found(table)` | applies `detection` by the format-independent rule | implement a format's own detection rule |
| `native_log_draw_density(table)` | reads `draw_prior.column` | find the density where the format keeps it |

For example, a format that marks its recovered injections with a flag:

```python
class FlaggedCsvLoader(CsvInjectionLoader):
    def found(self, table):
        return table.read("snr") > 10, "the campaign's own cut: snr > 10"


flagged = FlaggedCsvLoader(file="found.csv", parameters=["redshift"]).load()
print(flagged.metadata["detection"], flagged["redshift"])
```

## A custom catalogue loader

Suppose every event of a catalogue is in one `.npz` archive, as arrays named
`<event>/<column>`:

```python
rng = np.random.default_rng(0)
np.savez(
    "catalog.npz",
    **{
        f"{event}/{column}": rng.uniform(1.0, 2.0, n)
        for event, n in (("GW-A", 300), ("GW-B", 200))
        for column in ("mass", "redshift")
    },
)
```

The configuration subclasses {py:class}`~gwio.CatalogConfig`, and the loader
subclasses {py:class}`~gwio.CatalogLoader` with its two required hooks:
`event_names`, which lists the events, and `open_event`, a context manager that
yields one event's {py:class}`~gwio.Table`.

```python
class NpzCatalogConfig(gwio.CatalogConfig):
    file: FilePath


@gwio.register_loader("npz-catalog")
class NpzCatalogLoader(gwio.CatalogLoader[NpzCatalogConfig]):
    config_class = NpzCatalogConfig

    def event_names(self):
        with np.load(self.config.file) as archive:
            return tuple(sorted({key.split("/")[0] for key in archive.files}))

    @contextmanager
    def open_event(self, name, dataset):
        with np.load(self.config.file) as archive:
            columns = {
                key.split("/")[1]: archive[key]
                for key in archive.files
                if key.startswith(f"{name}/")
            }
        yield gwio.Table.from_columns(columns, where=f"event '{name}'")
```

Thinning, per-event overrides, prior handling and stacking are inherited:

```python
loader = NpzCatalogLoader(
    file="catalog.npz",
    parameters=["mass", "redshift"],
    max_samples=250,
    prior={"flat": True},
)
catalog = loader.load()
print(catalog)
print(loader.load_event("GW-B"))
print(catalog.stack().samples.shape)
```

`open_event` also receives the event's `dataset` override from the configuration's
`events`; a format with no notion of datasets ignores it, as this one does.

### One event, not a catalogue

A format with a single event subclasses {py:class}`~gwio.EventLoader` over a
{py:class}`~gwio.PosteriorConfig`, the settings a catalogue has without its `events`.
The hooks are `event_name()` and `open_event()`, neither taking an argument, and
`load()` returns the {py:class}`~gwio.EventPosterior`. {py:class}`~gwio.GWTCEventLoader`
is the one this package has.

### A prior the configuration cannot name

The optional hook of a catalogue loader is `log_prior`, which evaluates a configured
prior. Override it for a prior that {py:class}`~gwio.PriorConfig` has no name for,
and fall back to the default for the rest:

```python
class LogFlatMassLoader(NpzCatalogLoader):
    """Reads `flat` as flat in log(mass), which is what this pipeline sampled in."""

    def log_prior(self, prior, samples, column):
        if prior.flat:
            mass = samples[:, self.config.parameters.index("mass")]
            return -np.log(mass)
        return super().log_prior(prior, samples, column)


event = LogFlatMassLoader(
    file="catalog.npz", parameters=["mass", "redshift"], prior={"flat": True}
).load_event("GW-A")
print(np.allclose(event.log_prior, -np.log(event["mass"])))
```

## Registering a loader

{py:func}`~gwio.register_loader` gives a loader a name, for code that holds a name
and not the class: a command that takes the loader as an option, say. It was applied
as a decorator above, so both loaders are already available:

```python
print(gwio.available_loaders())
```

```python
import json

with open("csv.json", "w") as file:
    json.dump(
        {
            "file": "found.csv",
            "parameters": ["mass_1_source", "mass_2_source", "redshift"],
            "detection": None,
        },
        file,
    )

loader = gwio.loader_from_json("csv.json", "csv-injections")
print(type(loader).__name__, len(loader.load()))
```

Registration happens when the class is defined, so the module that defines a loader
has to be imported before the loader is asked for by name. A package of loaders does
that in its `__init__`:

```{code-block} python
# my_loaders/__init__.py
from .csv_injections import CsvInjectionLoader, CsvInjectionConfig
from .npz_catalog import NpzCatalogLoader, NpzCatalogConfig
```

and an analysis does `import my_loaders` before calling
{py:func}`~gwio.loader_from_json`. A loader that is only ever built directly, as
`CsvInjectionLoader(...)` or `CsvInjectionLoader.from_json(...)`, does not need to
be registered at all.

{py:class}`~gwio.LoaderKind` lists the loaders of this package only, an enumeration
being closed once it is defined, so a loader of yours is asked for by the string it
was registered under. A name belongs to one class: registering a second class under a taken name is an
error. The name lives in the registry alone. A configuration has no field for it, so a
JSON file is the same whichever way its loader is chosen.

## A loader of another category

For data that is neither injections nor a catalogue, subclass
{py:class}`~gwio.Loader` and {py:class}`~gwio.LoaderConfig` directly. The contract
is a `config_class` and a `load()`:

```python
class ThresholdsConfig(gwio.LoaderConfig):
    value: float = 8.0


@gwio.register_loader("thresholds")
class ThresholdsLoader(gwio.Loader[ThresholdsConfig, np.ndarray]):
    config_class = ThresholdsConfig

    def load(self):
        return np.full(len(self.config.parameters), self.config.value)


print(
    gwio.loader_from_config({"parameters": ["H1", "L1"]}, kind="thresholds").load()
)
```

## Checklist

1. Subclass the category's configuration and add your fields.
2. Subclass the category's loader; set `config_class`; implement the required
   hooks so that they yield a {py:class}`~gwio.Table`.
3. Raise {py:class}`~gwio.DataError` for a file that cannot be read as what the
   configuration says it is, with a message that names the file.
4. Decorate the loader with `@gwio.register_loader("name")` if it should be
   reachable by name.
5. Test it against a small file written by the test itself.

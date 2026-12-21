# Configuration

A loader's settings are a [Pydantic](https://docs.pydantic.dev) model. The model is
the user-facing half of a loader: it holds no reading logic, it validates what it is
given, and it converts to and from JSON. The loader holds one as `loader.config`.

```python
from gwio.synthetic import write_gwtc_event, write_lvk_injections

write_lvk_injections("injections.hdf5", n=5000, seed=0)
write_gwtc_event("GW150914.h5", n=800, seed=0)
write_gwtc_event("GW190521_074359.h5", n=900, seed=1)
```

## Models and loaders

Each loader has one configuration model:

| Loader | Configuration | Registered as |
|---|---|---|
| {py:class}`~gwio.LVKInjectionLoader` | {py:class}`~gwio.LVKInjectionConfig` | `LoaderKind.LVK_INJECTIONS`, `"lvk-injections"` |
| {py:class}`~gwio.GWTCLoader` | {py:class}`~gwio.GWTCConfig` | `LoaderKind.GWTC`, `"gwtc"` |
| {py:class}`~gwio.GWTCEventLoader` | {py:class}`~gwio.GWTCEventConfig` | `LoaderKind.GWTC_EVENT`, `"gwtc-event"` |

A loader is built from the model, from a dictionary of its fields, or from the fields
as keywords. The three are the same loader:

```python
import gwio

config = gwio.LVKInjectionConfig(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
)

loader = gwio.LVKInjectionLoader(config)
loader = gwio.LVKInjectionLoader(config.model_dump())
loader = gwio.LVKInjectionLoader(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
)
assert loader.config == config
```

## Validation

A configuration is checked when it is built, before any data is read. An unknown
field is refused by name, so a typo is an error and not a default silently taken:

```python
from pydantic import ValidationError

try:
    gwio.LVKInjectionConfig(file="injections.hdf5", paramters=["redshift"])
except ValidationError as error:
    print(error)
```

So is a file that is not there, a threshold that is not positive, a cut on a
parameter that is not loaded, or a prior stated two ways at once. A model is
*frozen*: once built it cannot be changed, so the configuration a result was loaded
under is the one that is written down. To vary one, copy it:

```python
stricter = config.model_copy(update={"nonfinite": "drop"})
```

Every error the package raises is a {py:class}`~gwio.GWIOError`, which is a
`ValueError`, as Pydantic's `ValidationError` is. `except ValueError` therefore
covers a configuration refused by its model and a file refused by a loader alike;
see [Errors](api/errors.md) for the classes in between.

## JSON files

A configuration is written to JSON with `to_json` and read back with `from_json`:

```python
from pathlib import Path

config.to_json("injections.json")
print(Path("injections.json").read_text())
```

```python
same = gwio.LVKInjectionConfig.from_json("injections.json")
assert same == config
```

Three ways lead from a JSON file to a loader. Use whichever matches what the calling
code knows:

```python
# 1. The class is known.
loader = gwio.LVKInjectionLoader.from_json("injections.json")

# 2. The loader is chosen by name: a member of LoaderKind.
loader = gwio.loader_from_json("injections.json", gwio.LoaderKind.LVK_INJECTIONS)

# 3. The settings are already a dictionary.
loader = gwio.loader_from_config(
    gwio.read_json("injections.json"), kind=gwio.LoaderKind.LVK_INJECTIONS
)
```

{py:class}`~gwio.LoaderKind` enumerates the loaders of this package. A member is a
string, so `"lvk-injections"` read from a command line works as well, and
`gwio.LoaderKind("lvk-injections")` turns it into the member, refusing a name that is
not one.

A file holds a configuration's fields and nothing else. Which loader it is for is said
by the call, as a class or as the name the class is registered under, and never by a
key in the file.

A file can leave fields for the caller to supply. A study states its parameters
once, where its model is described, and passes them to every loader; a field given
both in the file and by the caller is refused, not settled silently for either:

```python
import json

with open("catalog.json", "w") as file:
    json.dump({"pattern": "GW*.h5", "max_samples": 500}, file)

loader = gwio.GWTCLoader.from_json(
    "catalog.json", parameters=["mass_1_source", "mass_ratio", "redshift"]
)
print(loader.load())
```

A path inside a JSON file is read as it is written, so a relative one is relative to
the directory the program runs in, as it would be in Python.

## Settings every loader has

`parameters`
: The parameters to return, in the order of the columns of `samples`. The names in
  {py:class}`~gwio.Parameters` are the ones the package can derive and write priors
  over; any other name is read as the column of that name.

`nonfinite`
: What is done with a row holding a `nan` or an infinity. `"raise"`, the default,
  refuses the file. `"drop"` leaves the row out and logs how many were. There is no
  setting that keeps them.

## Injection settings

A complete configuration, as JSON:

```{code-block} json
{
  "file": "endo3_bbhpop-LIGO-T2100113-v12.hdf5",
  "parameters": ["mass_1_source", "mass_ratio", "redshift", "chi_eff"],
  "detection": {"ifar_threshold_yr": 1.0, "snr_threshold": 10.0},
  "draw_prior": {"spin_amax": 0.998},
  "cuts": {"mass_1_source": [2.0, 100.0], "redshift": [null, 1.9]},
  "extra_columns": ["optimal_snr_net"],
  "nonfinite": "drop"
}
```

### Which injections were found

`detection` is a {py:class}`~gwio.DetectionConfig`. An injection is found if it
clears *any* configured criterion:

| Field | Meaning |
|---|---|
| `ifar_threshold_yr` | Found if some pipeline's inverse false-alarm rate, in years, is above this. Default `1.0`; `null` applies no such criterion. |
| `ifar_columns` | The columns holding those rates. By default they are found by name: every column with `ifar` in it, or failing that every `far_*` / `*_far` column, inverted. |
| `snr_threshold` | Found if the signal-to-noise ratio is above this. Default `null`. |
| `snr_column` | The column `snr_threshold` applies to, on every row. |

With `snr_threshold` set and no `snr_column`, {py:class}`~gwio.LVKInjectionLoader`
applies the releases' own rule
({py:func}`~gwio.injections.lvk_found_injections`): the rows of a multi-run mixture
that came from O1 or O2, whose pipelines reported no false-alarm rate, are cut on
their optimal network SNR; and a file with no rates at all is cut on its observed
SNR.

Setting `"detection": null` keeps every row, for a file that holds only the
injections that were recovered. The criteria actually used are recorded in words in
`InjectionSet.metadata["detection"]`.

```python
injections = gwio.LVKInjectionLoader(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    detection={"ifar_threshold_yr": 10.0, "ifar_columns": ["ifar_gstlal"]},
).load()
print(injections.metadata["detection"])
```

### Columns, cuts and extras

`columns`
: Where a parameter is read from, when the file spells it differently: a column
  name, or several to try in order. The LVK spellings are built in
  ({py:data}`~gwio.injections.LVK_COLUMNS`); entries here are laid over them.

`cuts`
: Inclusive ranges on the loaded parameters, `[low, high]` with `null` for
  unbounded. An injection outside any of them is left out. `total_generated` is not
  changed by a cut: it is the number of injections *drawn*, which is what a
  selection-effects estimate divides by.

`extra_columns`
: Further columns carried along for the kept injections, as they are stored, in
  `InjectionSet.extras`.

`total_generated`, `analysis_time_yr`
: Override what the file states, or supply what it does not.

`draw_prior` is covered under [Priors](priors.md#the-draw-density-of-an-injection-set).

## Catalogue settings

A complete configuration, as JSON:

```{code-block} json
{
  "pattern": "GWTC-3/*_PEDataRelease_mixed_nocosmo.h5",
  "parameters": ["mass_1_source", "mass_ratio", "redshift", "chi_eff"],
  "datasets": ["C01:Mixed/posterior_samples", "C01:IMRPhenomXPHM/posterior_samples"],
  "max_samples": 4096,
  "seed": 0,
  "prior": {
    "mass": "flat-detector-components",
    "distance": "euclidean",
    "spin": "component"
  },
  "events": {
    "GW190425_081805": {"dataset": "C01:IMRPhenomPv2_NRTidal:LowSpin/posterior_samples"},
    "GW200115_042309": {"prior": {"mass": "flat-detector-components", "distance": "comoving"}}
  }
}
```

`files`, `pattern`
: The event files, one per event, or a glob that matches them. Give one or the
  other. Events are ordered by name, whatever order the filesystem lists them in.

`datasets`
: Where in a file the table may sit, in order of preference. A release names the
  group after the waveform an event was analysed with, and not every event has the
  same one, so each file is read at the first candidate it holds. Which one was read
  is in `EventPosterior.metadata["source"]`.

`event_name_regex`
: How an event's name is found in its file's name. The default matches `GW150914`
  and `GW190521_074359`; `null` names the event after the file.

`columns`
: Where a parameter is read from, when the file spells it differently.

`max_samples`, `seed`
: Keep at most this many samples per event, drawn without replacement and kept in
  the order they had. The draw depends on the seed and the event's name, so an event
  keeps the same samples whatever else is loaded beside it.

`events`
: Per-event exceptions, by event name: a `dataset` that takes the place of the
  candidates, a `prior` that takes the place of the catalogue's.

`prior` and `prior_handling` are covered under [Priors](priors.md).

```python
loader = gwio.GWTCLoader(
    pattern="GW*.h5",
    parameters=["chirp_mass", "mass_ratio", "luminosity_distance"],
    max_samples=500,
    seed=42,
)
print(loader.event_names())
print(loader.load_event("GW150914"))
```

## Single-event settings

{py:class}`~gwio.GWTCEventLoader` reads one event's file, and its `load()` returns the
{py:class}`~gwio.EventPosterior` itself. A complete configuration, as JSON:

```{code-block} json
{
  "file": "GWTC-3/IGWN-GWTC3p0-v1-GW190521_074359_PEDataRelease_mixed_nocosmo.h5",
  "parameters": ["mass_1_source", "mass_ratio", "redshift", "chi_eff"],
  "max_samples": 4096,
  "prior": {
    "mass": "flat-detector-components",
    "distance": "euclidean",
    "spin": "component"
  }
}
```

`file`
: The event's file.

`name`
: The event's name. Left out, it is found in the file's name by `event_name_regex`,
  as for a catalogue.

`datasets`, `event_name_regex`, `columns`, `max_samples`, `seed`, `prior`, `prior_handling`
: As for a catalogue. There is no `events`: with one event, what would be an
  override is the setting itself, so a table other than the default is named in
  `datasets`.

The samples kept depend on the seed and the event's name, so this is the event a
catalogue loader returns for the same file and settings, sample for sample.

# Design notes

gwio takes its design from two packages that each load this data for their own
inference code, [GWFlex](https://github.com/kokabsc/gwflex) and
[GWKokab](https://github.com/kokabsc/gwkokab). This page records what was taken from
each, what was changed, and why.

## What the two packages do

| | GWFlex | GWKokab |
|---|---|---|
| Configuration | One Pydantic model per loader, unknown fields forbidden, files checked when the model is built | Pydantic models, unknown fields forbidden; file lists resolved in `read_from_json` |
| Reading | `load()` is a method of the model | `load()` is a method of the model |
| Tables | A `Table` abstraction over compound datasets and groups of columns | Pandas data frames |
| Prior | One `ReferencePrior` model with three exclusive routes; per-file overrides | Six separate fields, default and per-file, for mass, spin and distance |
| Choosing a loader | The caller picks the class | A `kind`-like discriminator (`estimator_type`) in the JSON file, and a "custom" loader that imports a Python file by path |
| Output | JAX arrays inside the objects its likelihood takes | Lists of NumPy arrays |
| Dependencies | JAX, Equinox, NumPyro and more | JAX, pandas and more |

## What gwio keeps

From GWFlex:

- **Validation up front.** A model with unknown fields forbidden, and files checked
  when the configuration is built, so a mistake fails before anything is read.
- **The `Table`.** One shape for a compound dataset and for a group of columns, read
  column by column, so that a table of a million rows costs only the columns asked
  for.
- **Candidate paths.** Releases disagree on where a table sits and on how a column
  is spelled; a loader names the candidates in order and records which it read.
- **The prior as one model with exclusive routes**, and the rule that a prior nobody
  stated is not a flat one.
- **The change-of-variables code**, including the closed-form spin marginals.
- **The documentation theme and style.**

From GWKokab:

- **Loaders that can be asked for by name**, so that a program can take the loader as
  an option. The name is an argument here, not a field of the file as it is there.
- **Plain NumPy output.**
- **An escape hatch for formats the package does not know**, here as a registry of
  subclasses in place of importing a file by path.
- **A seed in the configuration**, in place of a JAX key passed to `load`.

## What gwio changes

**Configuration and loading are separate objects.** In both packages the model has
the `load` method. Here the model is data only and a loader holds one. The model can
then be written, compared and passed around without a reader attached, and a loader
can be subclassed without subclassing a Pydantic model's internals. The cost is two
classes per format, each a few lines.

**The pipeline is shared, and a format is a hook.** Both packages implement each
loader whole. Here a category base implements `load()` once and a format supplies a
`Table`. Detection, derived parameters, prior handling, thinning and non-finite
handling are written once and tested once, and a new format cannot forget one of
them.

**Nothing is folded into the prior.** GWFlex returns an "offset" that combines the
reference prior with the comoving volume element, because its likelihood wants that
sum. That is a modelling choice of one likelihood. gwio returns the prior density
alone and leaves the volume element to the population model.

**Prior handling is explicit and off by default.** With no `prior` configured,
`log_prior` is `None`, not zero: zero would be a claim that the prior is flat. The
samples are never changed unless `prior_handling="resample"` is set, and a
resampled event says that it is one.

**No framework arrays.** The output is NumPy. JAX, PyTorch and the rest accept NumPy
arrays, and none of them is needed to read a file.

**Three runtime dependencies.** `numpy`, `h5py` and `pydantic`. Two things that
would have added a fourth are done in NumPy: the cosmology is a tabulated flat
ΛCDM ({py:mod}`gwio.cosmology`), and the dilogarithm the `chi_eff` prior
needs is evaluated from its functional equations ({py:func}`~gwio.priors.dilog`).
Logging is the standard library's, under the logger name `gwio`.

## Decisions that could have gone the other way

**Subclassing, not composition, for formats.** A loader could have been a pipeline
object handed a "reader" object. A subclass with one required method is the smaller
thing to learn, and the category bases are the only inheritance there is: two
levels, no mixins.

**The loader's name is not in the configuration.** A first version carried it as a
`kind` field, so that `loader_from_json(path)` could dispatch on the file. The usual
call is `SomeLoader.from_json(path)`, where the class already says it, and the field
was then one more line in every file that could only be right or refused. The name is
now the argument of `register_loader("name")` and of `loader_from_json(path, "name")`,
and a file holds a configuration's fields alone. The built-in names are the members of
`gwio.LoaderKind`, so a call that names one of them is checked where it is written.

**One event has a loader of its own.** A catalogue loader already reads one event
with `load_event(name)`, and a second loader could look like a duplicate. It is there
for the caller who has one file and wants the event from `load()`, as every loader
gives its data, from a configuration that says `file` and has no `events` to leave
empty. The two do not share a base class, a catalogue's `load()` returning a
`Catalog`, but they share the pipeline, `read_posterior`, and the settings,
`PosteriorConfig`; the samples kept depend on the seed and the event's name alone, so
both return the same event from the same file.

**A decorator, not entry points, for registration.** Entry points would let an
installed package register loaders without being imported. They also make
registration depend on packaging metadata, which is harder to test and to see. An
import is explicit. Entry points can be added later without changing the decorator.

**Non-finite rows are refused by default.** Dropping silently is how a broken file
becomes a subtly wrong result. `nonfinite="drop"` is one word away and logs what it
dropped.

**Files must exist when a configuration is built.** This makes a configuration less
portable, since it cannot be validated on a machine without the data. It was chosen
because a run that fails in its first second is cheaper than one that fails after
its setup.

**Relative paths are relative to the working directory**, as in Python, not to the
JSON file. One rule for a path however it was given.

**`chi_p` is supported beside `chi_eff` only.** Its induced prior is known in closed
form jointly with `chi_eff` (Iwaya et al., arXiv:2312.08453), and that is the form
carried here, from GWFlex. It is built on a complex dilogarithm, which is written in
NumPy for the same reason the real one is: SciPy would be a dependency for one
function. `chi_p` alone has no closed form here, and the `column` route covers it.

**A logarithmic mass is the mass, relabelled at the end.** `log_mass_1_source` and its
three siblings are read and derived as the masses they are logarithms of, through the
same six mass pairs, and only the last step differs: the value is the logarithm and a
density gains the factor of the mass. No mass pair had to be written twice for it.

**An unstated spin is integrated out of a draw density under an assumption.** The
alternative, returning the joint density and leaving the marginalisation to the
user, is what `"coordinates": "native"` does. The default was chosen because the
marginal is what a population over masses and redshift needs, and every use of the
assumption is recorded in the result.

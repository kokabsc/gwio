# Changelog

All notable changes to this project are recorded in this file. The layout follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); before 1.0, a minor
release may break the API.

## 0.1.0 - Unreleased

The first release.

### Added

- `LVKInjectionLoader`: the found injections of an LVK sensitivity campaign, as an
  `InjectionSet`, with configurable detection thresholds, cuts and extra columns.
- `GWTCLoader`: the posterior samples of a catalogue of events, one file per event,
  as a `Catalog` of `EventPosterior`, with per-event overrides and `Catalog.stack()`.
- `GWTCEventLoader`: one event's file, as its `EventPosterior`.
- Loader settings are frozen Pydantic models that refuse unknown fields, written to
  JSON with `to_json` and read back with `from_json`.
- A loader registry (`register_loader`, `loader_from_config`, `loader_from_json`) and
  `LoaderKind`, which names the loaders: `"lvk-injections"`, `"gwtc"`, `"gwtc-event"`.
- Base classes for loaders of other layouts: `Loader`, `InjectionLoader`,
  `CatalogLoader` and `EventLoader`.
- A prior is evaluated only when the configuration states one: `PriorConfig` takes a
  named prior, a column of the file, or `flat`.
- Named priors: three over the masses, `euclidean` and `comoving` over the distance,
  and `component` over the spins, with the Jacobian onto the loaded parameters.
- `prior_handling`: `"attach"` returns `log_prior` beside the unchanged samples;
  `"resample"` redraws them with the prior divided out and marks the event.
- `draw_prior`: the draw density of an injection set, as `InjectionSet.log_draw_prior`.
- The `Parameters` vocabulary of masses, distances and spins in the detector and
  source frames; any other name is read as the column of that name.
- Logarithmic component masses: `log_mass_1`, `log_mass_2` and their `_source` forms.
- The effective spins `chi_eff` and `chi_p`, with closed-form priors for `chi_eff` and
  for the pair `(chi_eff, chi_p)`; a prior over `chi_p` alone is not implemented.
- `gwio.cosmology`: flat cosmologies by name, `Planck15` by default.
- Errors derive from `GWIOError`, which is a `ValueError`.
- Output is NumPy arrays; the runtime dependencies are `numpy`, `h5py` and `pydantic`.
- `gwio.synthetic`: `write_lvk_injections` and `write_gwtc_event` write small files in
  the released layouts, for trying the loaders and for tests.

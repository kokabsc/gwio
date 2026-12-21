# Priors

A loader evaluates a prior only when its configuration says so. With no prior
configured, none is evaluated and none is assumed: the field that would hold it is
`None`. This page says what each configured prior is.

```python
from gwio.synthetic import write_gwtc_event, write_lvk_injections

write_lvk_injections("injections.hdf5", n=20000, seed=0)
write_gwtc_event("GW150914.h5", n=20000, seed=0)
```

## Three things that are kept apart

| What | Where | When |
|---|---|---|
| The posterior samples as released | `EventPosterior.samples` | always, unless `reweighted` is `True` |
| The prior they were drawn under | `EventPosterior.log_prior` | only if `prior` is configured; otherwise `None` |
| Samples with the prior divided out | `EventPosterior.samples` of an event whose `reweighted` is `True` | only if `prior_handling="resample"`, or `event.resample()` is called |

Evaluating a prior never changes the samples. Dividing it out is a separate, explicit
step that returns a new, marked object.

## The prior of a posterior

Parameter-estimation samples $\theta_i$ are drawn from a posterior
$p(\theta \mid d) \propto \mathcal{L}(d \mid \theta)\,\pi(\theta)$. A population
analysis needs the likelihood, so it divides the prior back out:

$$
\int \mathcal{L}(d \mid \theta)\, p_{\rm pop}(\theta \mid \Lambda)\,\mathrm{d}\theta
\;\propto\; \frac{1}{N} \sum_{i=1}^{N}
\frac{p_{\rm pop}(\theta_i \mid \Lambda)}{\pi(\theta_i)} .
$$

`log_prior` is $\log \pi(\theta_i)$. Two things about it are fixed:

- It is a density **over the parameters that were loaded**. The standard prior is
  flat in detector-frame component masses; over $(m_1^{\rm src}, q, z)$ the same
  prior has density $m_1^{\rm src}(1+z)^2$. The Jacobian is included, so the number
  can be divided into a population density written in the loaded parameters with
  nothing further to do.
- It is **unnormalised**: correct up to a constant that does not depend on the
  sample, which is all the sum above needs.

### Stating it

`prior` is a {py:class}`~gwio.PriorConfig`, and it takes exactly one of three
routes.

**Named.** `mass`, `distance` and `spin` name the prior the samples were drawn
under. Any of them may be left out, and that factor is then not included.

| Field | Value | Meaning |
|---|---|---|
| `mass` | `"flat-detector-components"` | flat in $(m_1^{\rm det}, m_2^{\rm det})$, the LVK default |
| | `"flat-detector-chirp-mass-ratio"` | flat in $(\mathcal{M}^{\rm det}, q)$ |
| | `"flat-source-components"` | flat in $(m_1^{\rm src}, m_2^{\rm src})$ |
| `distance` | `"euclidean"` | $\pi(d_L) \propto d_L^2$, the `nocosmo` samples of a release |
| | `"comoving"` | uniform in comoving volume and source-frame time, $\pi(z) \propto \frac{\mathrm{d}V_c}{\mathrm{d}z}\frac{1}{1+z}$, the `cosmo` samples |
| `spin` | `"component"` | magnitudes uniform on $[0, a_{\max}]$, orientations isotropic |
| `spin_amax` | number | $a_{\max}$, default `1.0` |
| `cosmology` | name | what a distance and a frame change are computed with, default `"Planck15"` |

```python
import gwio

catalog = gwio.GWTCLoader(
    files=["GW150914.h5"],
    parameters=["mass_1_source", "mass_ratio", "redshift", "chi_eff"],
    prior={
        "mass": "flat-detector-components",
        "distance": "euclidean",
        "spin": "component",
    },
).load()
event = catalog["GW150914"]
print(event.log_prior.shape, event.reweighted)
```

**A column.** `column` names a column of the posterior table that already holds the
prior of each sample; `column_is_log` (default `true`) says whether it is
$\log\pi$ or $\pi$. The column has to be a density over the parameters being
loaded. The `log_prior` column of a GWTC release is over the *sampler's*
coordinates, which are usually not the ones a population is written in.

**Flat.** `"flat": true` states that the samples were drawn under a prior flat in
exactly the loaded parameters, so $\log\pi = 0$. It is a claim about the data, which
is why it has to be made and is not what an empty configuration means.

The routes are exclusive, and an empty `prior` is refused. To evaluate no prior,
leave `prior` out.

### Which parameters a named prior is defined over

A density exists only over a set of coordinates, so a named prior needs the loaded
parameters to be ones it can be written over. What cannot be done is refused with a
{py:class}`~gwio.ConfigurationError` that says why.

| Factor | Parameters it is defined over |
|---|---|
| `mass` | one of the pairs `(mass_1, mass_2)`, `(mass_1, mass_ratio)`, `(chirp_mass, mass_ratio)`, or the same in the source frame: `(mass_1_source, mass_2_source)`, `(mass_1_source, mass_ratio)`, `(chirp_mass_source, mass_ratio)`. A source-frame pair also needs `redshift` or `luminosity_distance`. A component mass may be given as its logarithm: `log_mass_1`, `log_mass_2`, `log_mass_1_source`, `log_mass_2_source`. |
| `distance` | `redshift` or `luminosity_distance`, not both |
| `spin` | per spin, `(a_i, cos_tilt_i)`, either alone, or the aligned component `chi_i`; or `chi_eff`, alone or with `chi_p`, for both spins together, which is conditional on the mass ratio and so needs a mass pair. A spin with no parameter loaded contributes nothing. |

The densities induced on `chi_i`, `chi_eff` and the pair `(chi_eff, chi_p)` are
marginals, not changes of variables, and their closed forms are
{py:func}`~gwio.priors.aligned_spin_prior`,
{py:func}`~gwio.priors.chi_effective_prior` and
{py:func}`~gwio.priors.chi_effective_chi_p_prior`. `chi_p` is
$\max\!\big(a_1\sin\theta_1,\; q\,\tfrac{3+4q}{4+3q}\,a_2\sin\theta_2\big)$, and its
density is implemented jointly with `chi_eff` only; for `chi_p` alone, state the prior
through a `column`.

A logarithmic mass is the natural logarithm of the mass, and a density over it is the
density over the mass times the mass, since $\mathrm{d}m = m\,\mathrm{d}\log m$. This
is applied on the named route. A prior stated as `flat` or read from a `column` is taken
as it is stated, over the parameters as they are named.

### Per-event priors

The events of a release were not all analysed under one prior. `events` overrides
the catalogue's `prior` for the events it names, and `"prior": null` there means
that event has none evaluated:

```{code-block} json
{
  "prior": {"mass": "flat-detector-components", "distance": "euclidean"},
  "events": {
    "GW190425_081805": {"prior": {"mass": "flat-detector-chirp-mass-ratio", "distance": "euclidean"}}
  }
}
```

## Dividing the prior out

`prior_handling` says what is done with a configured prior.

`"attach"` (the default)
: The prior is evaluated and returned beside the untouched samples. This is what an
  analysis that reweights by $p_{\rm pop}/\pi$ itself wants.

`"resample"`
: The samples are also redrawn, with replacement, with weights
  $w_i \propto 1/\pi(\theta_i)$. The result follows the likelihood over the loaded
  parameters, which is the posterior under a prior flat in them. The event is marked
  `reweighted=True`, its `log_prior` is zero, and the effective sample size the draw
  was made from is in its metadata. `max_samples` is then how many are drawn.

```python
loader = gwio.GWTCLoader(
    files=["GW150914.h5"],
    parameters=["mass_1", "mass_2", "luminosity_distance"],
    prior={"mass": "flat-detector-components", "distance": "euclidean"},
    prior_handling="resample",
    max_samples=2000,
)
event = loader.load_event("GW150914")
print(event.reweighted, len(event), event.metadata["effective_sample_size"])
```

The same step is available on an event that has a prior attached, which leaves the
original as it was:

```python
attached = gwio.GWTCLoader(
    files=["GW150914.h5"],
    parameters=["mass_1", "mass_2", "luminosity_distance"],
    prior={"mass": "flat-detector-components", "distance": "euclidean"},
).load_event("GW150914")

weights = attached.importance_weights()  # normalised, proportional to 1/prior
n_eff = attached.effective_sample_size()
redrawn = attached.resample(2000, rng=0)  # a new event; `attached` is unchanged
```

Resampling costs samples: what is left is worth `effective_sample_size` independent
draws, however many are drawn. Where the analysis can carry `log_prior` instead,
`"attach"` loses nothing.

A sample at which the prior is zero or not finite could not have been drawn under
it, which means the prior configured is not the one the samples have. Such rows fall
under `nonfinite`: refused by default, dropped and counted under `"drop"`.

## The draw density of an injection set

The injections of a campaign are draws from a known density $p_{\rm draw}$, and the
selection-effects estimate divides by it:

$$
\hat\mu(\Lambda) \;\propto\; \frac{1}{N_{\rm draw}} \sum_{j\,\in\,\text{found}}
\frac{p_{\rm pop}(\theta_j \mid \Lambda)}{p_{\rm draw}(\theta_j)} .
$$

Setting `draw_prior` (a {py:class}`~gwio.DrawPriorConfig`) loads
$\log p_{\rm draw}(\theta_j)$ as `InjectionSet.log_draw_prior`. The injections are
never reweighted or resampled. $N_{\rm draw}$ is `InjectionSet.total_generated`.

| Field | Meaning |
|---|---|
| `coordinates` | `"parameters"` (default) carries the density onto the loaded parameters. `"native"` returns it as the file states it, over source-frame component masses, redshift and Cartesian spins. |
| `column`, `column_is_log` | The column holding the native density. Left out, {py:class}`~gwio.LVKInjectionLoader` finds it the way the release states it: `sampling_pdf`, the joint `lnpdraw_*` column, or the seven O4a factors. |
| `weights_column` | A column the density is divided by. |
| `spin_amax` | The largest spin magnitude the campaign drew. |

Unlike a posterior's prior, this density is normalised, as the files state it.
`InjectionSet.draw_prior_parameters` names the coordinates it is over.

```python
injections = gwio.LVKInjectionLoader(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    draw_prior={"coordinates": "parameters", "spin_amax": 1.0},
).load()
print(injections.draw_prior_parameters)
for note in injections.metadata["notes"]:
    print("-", note)
```

### What carrying the density assumes

Masses and distance are changes of variables, and their Jacobians are exact:
$(1+z)^{-2}$ for detector-frame components, $m_1$ for the pair $(m_1, q)$,
$m_1\,(1+q)^{1/5} q^{-3/5}$ for $(\mathcal{M}, q)$, and
$(\mathrm{d}d_L/\mathrm{d}z)^{-1}$ for the luminosity distance. Magnitude and tilt
of a spin are a change of variables from its Cartesian components too, with the
azimuth integrated over.

Everything else about the spins is a marginal, and takes one assumption: that the
campaign drew spin magnitudes uniformly up to `spin_amax` and orientations
isotropically, which the LVK campaigns do. Under it:

- a spin that is **not among the parameters** is integrated out, so that a density
  over masses and redshift alone is the marginal and not the joint;
- `chi_1`, `chi_2` and `chi_eff` get the closed-form marginal in place of the
  component density.

Each use of the assumption is written to `InjectionSet.metadata["notes"]`, as the
example above prints. If a campaign drew its spins some other way, use
`"coordinates": "native"` and carry the density yourself.

A draw density needs a mass pair and a distance among the parameters. A density over
the redshift alone, say, would need the masses integrated out, which the file gives
no way to do, and is refused.

## Checking a prior

Because the synthetic posterior of {py:func}`~gwio.synthetic.write_gwtc_event` is a
draw from the standard prior itself, it makes a direct check: with the prior divided
out, the samples should be flat in the loaded parameters. The luminosity distance
goes from $\pi(d_L) \propto d_L^2$ on $[500, 4000]$ Mpc, whose mean is near 3000, to
uniform, whose mean is 2250:

```python
print(round(attached["luminosity_distance"].mean()))
print(round(attached.resample(rng=0)["luminosity_distance"].mean()))
```

The test suite checks every supported combination of parameters this way.

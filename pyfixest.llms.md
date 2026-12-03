![PyFixest logo](figures/pyfixest-logo.png)

# PyFixest: Fast High-Dimensional Fixed Effects Regression in Python

[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/license/mit) ![Python Versions](https://img.shields.io/badge/Python-3.11–3.15-blue) [![PyPI Version](https://img.shields.io/pypi/v/pyfixest.svg)](https://pypi.org/project/pyfixest/) [![Coverage](https://codecov.io/gh/py-econometrics/pyfixest/branch/master/graph/badge.svg)](https://codecov.io/gh/py-econometrics/pyfixest) [![Downloads](https://img.shields.io/pepy/dt/pyfixest.png)](https://pepy.tech/project/pyfixest) [![Downloads](https://img.shields.io/pypi/dm/pyfixest.png)](https://pepy.tech/project/pyfixest)

[![](https://img.shields.io/discord/1259933360726216754.svg?label=&logo=discord&logoColor=ffffff&color=7389D8&labelColor=6A7EC2&style=flat-square)](https://discord.gg/gBAydeDMVK)

Project Chat

[Docs](https://pyfixest.org/pyfixest.html) · [Quickstart](https://pyfixest.org/getting-started.html) · [Function & API Reference](https://pyfixest.org/reference/) · [DeepWiki](https://deepwiki.com/py-econometrics/pyfixest) · [Benchmarks](https://github.com/py-econometrics/pyfixest/tree/master/benchmarks) · [Contributing](https://pyfixest.org/contributing.html) · [Changelog](https://pyfixest.org/changelog.html)

`PyFixest` is a Python package for fast high-dimensional fixed effects regression.

The package aims to mimic the syntax and functionality of [Laurent Bergé’s](https://sites.google.com/site/laurentrberge/) formidable [fixest](https://github.com/lrberge/fixest) package as closely as Python allows. If you know `fixest` well, the goal is that you won’t have to read the docs to get started! In particular, `PyFixest` mirrors `fixest`’s defaults wherever possible.

For questions on `PyFixest`, head over to our [GitHub discussions](https://github.com/py-econometrics/pyfixest/discussions), or join our [Discord server](https://discord.gg/gBAydeDMVK).

## Features

- **Estimation**
  - **OLS**, **WLS**, **IV**, and **GLMs** (Poisson, logit, probit, gaussian) with high-dimensional fixed effects
  - Different **demeaners and their backends** (MAP, [within](https://github.com/py-econometrics/within) LSMR, torch LSMR) on CPU and GPU
  - Fast **quantile regression** via an interior-point solver
  - **Difference-in-differences** estimators, including TWFE, `Did2s`, local projections, and Sun-Abraham event studies
  - Regression **decomposition** following [Gelbach (2016)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1425737)
  - **Varying slopes** for fixed effects with `f[x]` and `f[[x]]`
  - **Multiple estimation** with stepwise operators
- **Inference**
  - Several **robust**, **cluster-robust**, and **HAC variance-covariance** estimators
  - **Wild cluster bootstrap** inference via [wildboottest](https://github.com/py-econometrics/wildboottest)
  - **Multiple testing** corrections and simultaneous confidence intervals
  - Fast **randomization inference**
  - The **causal cluster variance estimator (CCV)**
  - **Safe anytime-valid inference (SAVI)** for sequential monitoring, with anytime-valid p-values, e-values, and confidence sequences following [Lindon et al. (2026)](https://doi.org/10.1080/01621459.2026.2692052)
- **Post-Estimation & Reporting**
  - **Publication-ready tables** with [Great Tables](https://posit-dev.github.io/great-tables/user-guide/introduction.html) or LaTeX booktabs via the [maketables library](https://github.com/py-econometrics/maketables)

## Installation

You can install the release version from `PyPI` by running

``` bash
# inside an active virtual environment
python -m pip install pyfixest
```

or the development version from github by running

``` bash
python -m pip install git+https://github.com/py-econometrics/pyfixest
```

Optional dependencies

For visualization features using the `lets-plot` backend, install:

``` bash
python -m pip install pyfixest[plots]
```

`matplotlib` is included by default, so plotting works without this extra.

To run the LSMR demeaner via `PyTorch` (CPU and GPU), you need to install `PyTorch`, which you can do via

``` bash
python -m pip install pyfixest[torch]
```

For GPU acceleration on CUDA, you additionally need to install a CUDA-enabled torch build. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for details.

Then use the typed `demeaner` API:

``` python
# CPU
pf.feols(
    "Y ~ X1 | f1 + f2",
    data=data,
    demeaner=pf.LsmrDemeaner(backend="torch", device="cpu"),
)

# CUDA GPU
pf.feols(
    "Y ~ X1 | f1 + f2",
    data=data,
    demeaner=pf.LsmrDemeaner(backend="torch", device="cuda"),
)
```

## Quickstart

``` python
import pyfixest as pf

data = pf.get_data()
pf.feols("Y ~ X1 | f1 + f2", data=data).summary()
```

    ###

    Estimation:  OLS
    Dep. var.: Y, Fixed effects: f1+f2
    Inference:  iid
    Observations:  997

    | Coefficient   |   Estimate |   Std. Error |   t value |   Pr(>|t|) |   2.5% |   97.5% |
    |:--------------|-----------:|-------------:|----------:|-----------:|-------:|--------:|
    | X1            |     -0.919 |        0.060 |   -15.322 |      0.000 | -1.037 |  -0.802 |
    ---
    RMSE: 1.441 R2: 0.609 R2 Within: 0.2

Use `f1[X2]` to let the slope on `X2` vary across levels of `f1`:

``` python
pf.feols("Y ~ X1 | f1[X2] + f2", data=data).summary()
```

`PyFixest` also supports multiple estimation with stepwise operators:

``` python
fit = pf.feols("sw(Y, Y2) ~ X1 | csw0(f1, f2)", data=data, vcov={"CRV1": "group_id"})
fit.etable()
```

For more examples, see the [quickstart](https://pyfixest.org/getting-started.html) and the [formula syntax tutorial](https://pyfixest.org/tutorials/formula-syntax.html).

## Benchmarks

The DGPs follow the “simple” and “difficult” designs from the [fixest benchmarks](https://github.com/kylebutts/fixest_benchmarks). The figure shows timings for regressions with `k=10` regressors and plots the median runtime across three runs for PyFixest MAP, PyFixest within, PyFixest torch on CUDA GPU, fixest, and FixedEffectModels.jl.

![Fixed-effects OLS benchmark for k=10 comparing PyFixest MAP, PyFixest within, PyFixest torch GPU, fixest, and FixedEffectModels.jl](explanation/figures/base-benchmarks/bench_readme.png)

To reproduce the benchmarks, run the modular benchmark script:

``` bash
python benchmarks/modular/benchmark_main.py
```

For the full benchmark suite, see the [`benchmarks/`](https://github.com/py-econometrics/pyfixest/tree/master/benchmarks) directory and the note on [difficult fixed effects problems](https://pyfixest.org/explanation/difficult-fixed-effects.html).

## Learn More

- [Quickstart](https://pyfixest.org/getting-started.html)
- [Function & API Reference](https://pyfixest.org/reference/)
- [Difference-in-Differences](https://pyfixest.org/tutorials/difference-in-differences.html)
- [Quantile Regression](https://pyfixest.org/tutorials/quantile-regression.html)
- [Changelog](https://pyfixest.org/changelog.html)
- [Contributing](https://pyfixest.org/contributing.html)

## Using PyFixest with Coding Agents

PyFixest ships an agent skill inside the installed package at `pyfixest/skills/pyfixest/SKILL.md`. It tells coding agents how to call the current API and which R `fixest`, Stata and statsmodels habits to avoid. The [Agent Skill page](https://pyfixest.org/skills.html) shows how to copy it into your project, and [llms.txt](https://pyfixest.org/llms.txt) indexes the documentation for LLMs.

## Acknowledgements

First and foremost, we want to acknowledge [Laurent Bergé’s](https://sites.google.com/site/laurentrberge/) formidable [fixest](https://github.com/lrberge/fixest), which [is so good we decided to stick to its API and conventions](https://youtu.be/kSQxGGA7Rr4?si=8-wTbzLPnIZQ7lYI&t=576) as closely as Python allows. Without `fixest`, `PyFixest` likely wouldn’t exist - or at the very least, it would look very different.

For a full list of software packages and papers that have influenced PyFixest, please take a look at the [Acknowledgements page](https://pyfixest.org/acknowledgements.html).

We thank all institutions that have funded or supported work on PyFixest!

![AAI Institute logo](figures/aai-institute-logo.svg)

## How to Cite

If you want to cite PyFixest, you can use the following BibTeX entry:

``` bibtex
@software{pyfixest,
  author  = {{The PyFixest Authors}},
  title   = {{pyfixest: Fast high-dimensional fixed effect estimation in Python}},
  year    = {2025},
  url     = {https://github.com/py-econometrics/pyfixest}
}
```

## Support PyFixest

If you enjoy using `PyFixest`, please consider donating to [GiveDirectly](https://donate.givedirectly.org/dedicate) and dedicating your donation to `pyfixest.dev@gmail.com`. You can also leave a message through the donation form; your support and encouragement mean a lot to the developers.

## Call for Contributions

Thanks for showing interest in contributing to `pyfixest`! We appreciate all contributions and constructive feedback, whether that be reporting bugs, requesting new features, or suggesting improvements to documentation.

If you’d like to get involved, but are not yet sure how, please feel free to send us an [email](mailto:alexander-fischer1801@t-online.de). Some familiarity with either Python or econometrics will help, but you really don’t need to be a `numpy` core developer or have published in [Econometrica](https://onlinelibrary.wiley.com/journal/14680262) =) We’d be more than happy to invest time to help you get started!

## Contributors ✨

Thanks goes to these wonderful people:

[TABLE]

This project follows the [all-contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind welcome!

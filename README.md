# discrete_quant

Exact, discrete counterparts of methods that are usually computed with real
numbers, and their application to market data.

| Directory | Contents | Documentation |
|---|---|---|
| `discrete_quant/dcm/` | Discrete Computational Mathematics: the application-independent foundation (number systems, operators, certificates, probability, statistics, optimisation, learning). Standard library only. | `discrete_quant/dcm/README.md` |
| `discrete_quant/discrete/` | The finance package: exact returns, moments, dependence, risk, paths and dynamics on daily and tick data, with experiments. | `discrete_quant/discrete/README.md`, `discrete_quant/discrete/REPORT.md` |
| `discrete_quant/discrete/reference/` | The two working papers the code implements. | |

`discrete` is built on `dcm`: its `Rational` is a strict subclass of the
foundation's `Fraction`, its errors and orderings are the foundation's, and its
linear algebra, rank statistics and graph operators call the foundation's
routines (`discrete_quant/discrete/tests/test_foundation.py`). `dcm` does not
import `discrete`.

## Tests

```
python3 -m unittest discover -s discrete_quant/dcm/tests -t .
python3 -m unittest discover -s discrete_quant/discrete/tests -t .
```

## Research environment

The exact cores need no third-party packages. The experiments on market data do:

```
uv venv discrete_quant/discrete/.venv --python 3.12
uv pip install --python discrete_quant/discrete/.venv/bin/python -r discrete_quant/discrete/requirements-research.txt
bash discrete_quant/discrete/native/build.sh        # optional compiled kernels
```

Market data (`discrete_quant/discrete/data*`) is not tracked. `discrete_quant/discrete/tools/*.R` fetches it.

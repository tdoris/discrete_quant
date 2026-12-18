# discrete_quant

Exact, discrete counterparts of methods that are usually computed with real
numbers, and their application to market data.

| Directory | Contents | Documentation |
|---|---|---|
| `dcm/` | Discrete Computational Mathematics: the application-independent foundation (number systems, operators, certificates, probability, statistics, optimisation, learning). Standard library only. | `dcm/README.md` |
| `discrete/` | The finance package: exact returns, moments, dependence, risk, paths and dynamics on daily and tick data, with experiments. | `discrete/README.md`, `discrete/REPORT.md` |
| `discrete/reference/` | The two working papers the code implements. | |

`dcm` does not import `discrete`. `discrete` does not yet use `dcm`; the two agree
where they overlap (`dcm/tests/test_against_discrete.py`).

## Tests

```
python3 -m unittest discover -s dcm/tests -t .
python3 -m unittest discover -s discrete/tests -t .
```

## Research environment

The exact cores need no third-party packages. The experiments on market data do:

```
uv venv discrete/.venv --python 3.12
uv pip install --python discrete/.venv/bin/python -r discrete/requirements-research.txt
bash discrete/native/build.sh        # optional compiled kernels
```

Market data (`discrete/data*`) is not tracked. `discrete/tools/*.R` fetches it.

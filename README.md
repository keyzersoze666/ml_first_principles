# Machine learning algorithms

From the directory containing `requirements.txt`, create a Python 3 environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, run `py -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell.

Install the dependencies and run an example.

```sh
python -m pip install -r requirements.txt
python -m demos.nearest_neighbors
```

Run the tests.

```sh
python -m pip install pytest
python -m pytest -q tests
```

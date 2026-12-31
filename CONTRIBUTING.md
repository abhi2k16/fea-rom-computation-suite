# Contributing

This note records the install, test, header, and reporting steps the repository already uses.

## Install for development

Clone the repository and work from its root. Install both packages in editable mode, with the `dev` extra. The root README uses:

```
pip install -e "fea_engine[plot,dev]"
pip install -e "rom_engine[fea,dev]"
```

The test workflow installs the same extras from the repository root with:

```
pip install -e "./fea_engine[dev,plot]" -e "./rom_engine[dev]" pandas
```

The full workflow job also installs `pytest-xdist`:

```
pip install -e "./fea_engine[dev,plot]" -e "./rom_engine[dev]" pandas pytest-xdist
```

## Run the tests

The root README runs each suite from its package folder:

```
cd fea_engine  && pytest tests/ -q
cd rom_engine  && pytest tests/ -q
```

The workflow runs, from each package folder:

```
cd fea_engine
pytest tests -q -rs -n auto
```

```
cd rom_engine
pytest tests -q -rs -n auto
```

`-n auto` needs `pytest-xdist`.

## Source headers

`.github/workflows/tests.yml` requires `SPDX-License-Identifier: MIT` in the first four lines of each Python file. It skips `setup.py` and the directories `.git`, `__pycache__`, `build`, `dist`, `.venv`, and `venv`.

The package modules use this copyright and SPDX header:

```
# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
```

## Report an error

Report an error on the [issues page](https://github.com/abhi2k16/fea-rom-computation-suite/issues) of the repository. The book names the same page.

A vulnerability report belongs in [SECURITY.md](SECURITY.md), and stays private until the problem is fixed.

## Documentation

A user-visible change also updates [CHANGELOG.md](CHANGELOG.md). When the public interface changes, also update [USER_GUIDE.md](USER_GUIDE.md) or [API_REFERENCE.md](API_REFERENCE.md). After editing `API_REFERENCE.md`, rebuild the page with `python tools/build_user_guide_html.py API_REFERENCE.md API_REFERENCE.html`. The rendered API page is [API_REFERENCE.html](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html). After editing `USER_GUIDE.md`, rebuild the page with `python tools/build_user_guide_html.py`. The rendered user guide is [USER_GUIDE.html](https://abhi2k16.github.io/fea-rom-computation-suite/USER_GUIDE.html). [docs/index.md](docs/index.md) lists both pages with the other documents.

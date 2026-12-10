# Checkpoint 17A environment

Recorded 10 December 2026, afternoon Pacific Time. The upstream tree at `/home/ubuntu/RashomonDR` was not edited. Editable installs added `__pycache__` and `*.egg-info` only.

## Upstream

| Item | Value |
| --- | --- |
| Repository | https://github.com/williamsyy/RashomonDR |
| Commit | `0ab277dd5c7d68651d9c647bf333dd1667480875` |
| Tip of `main` | same commit. No newer revision |
| Diff from the code upload `9f96a6c` | `README.md` only |

## Machine

| Item | Value |
| --- | --- |
| OS | Linux 6.18.67+, x86_64 |
| CPU | 4 cores, Intel Xeon, no GPU (`torch.cuda.is_available()` is false) |
| RAM | 15 GiB total |
| Disk free | about 243 GB |

The paper's Appendix E machine is an Intel Xeon Gold 5317 and an NVIDIA A5000 with 128 GB of RAM. This machine is not that machine.

## Interpreter

Python 3.12.3. The paramrepulsor `requirements.txt` pins `pytorch==2.0` and `pytorch-lightning==2.0.0`. Those pins do not install on Python 3.12. The isolated environment uses the CPU wheels that do install. This is a documented deviation, not a source edit.

| Package | Version used | What the repository asks for |
| --- | --- | --- |
| torch | 2.15.0+cpu | `pytorch==2.0` in paramrepulsor `requirements.txt` |
| pytorch-lightning | 2.6.6 | `pytorch-lightning==2.0.0` |
| numpy | 2.2.6 | `numpy` |
| scikit-learn | 1.10.0 | `scikit-learn` |
| pandas | 2.2.3 | unpinned. 3.1.2 breaks `experiment_2.py` |
| scipy | 1.18.1 | `scipy` |
| matplotlib | 3.11.2 | `matplotlib` |
| numba | 0.68.1 | `numba` |
| annoy | 1.17.3 | `annoy` |
| pacmap | 0.9.1 | imported by the scripts, not listed in the README install line |
| scanpy | 1.12.6 | not listed. `parampacmap.utils.data` imports it |
| pykeops | not installed | declared by contrastive-ne. CPU `CNE.fit` uses annoy when CUDA is absent |
| contrastive-ne | 0.3.8, editable, `--no-deps` | `pip install -e ./code/contrastive-ne` |
| parampacmap | 0.1.0, editable, `--no-deps` | `pip install -e ./code/paramrepulsor` |

The full freeze is `pip-freeze.txt` in this directory. The virtualenv is `/home/ubuntu/rashomon-venv` and is not part of the REDR git tree.

## Why pandas is 2.2.3

The first refinement call used pandas 3.1.2. Unmodified `experiment_2.py` line 95 raised `KeyError: "['x'] not in index"`. Pandas 3 drops the grouping column from `DataFrameGroupBy.apply`, so `nsmallest` no longer returns column `x`. Pandas 2.2.3 still returns that column and emits a `DeprecationWarning`. The same unmodified script then exited 0. No line of `experiment_2.py` was changed. scanpy 1.12.6 and anndata 0.13.5 declare `pandas>=2.3`; the image loaders used here do not call them.

## Install commands

```bash
python3 -m venv /home/ubuntu/rashomon-venv
/home/ubuntu/rashomon-venv/bin/pip install -U pip
/home/ubuntu/rashomon-venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/home/ubuntu/rashomon-venv/bin/pip install 'numpy>=1.26,<2.3' scikit-learn matplotlib pandas annoy scipy numba seaborn tqdm 'pytorch-lightning>=2.2' pacmap scanpy
/home/ubuntu/rashomon-venv/bin/pip install --no-deps -e /home/ubuntu/RashomonDR/code/contrastive-ne
/home/ubuntu/rashomon-venv/bin/pip install --no-deps -e /home/ubuntu/RashomonDR/code/paramrepulsor
/home/ubuntu/rashomon-venv/bin/pip install 'pandas==2.2.3'
```

`num_workers=12` was left as written in both experiment scripts. This machine has 4 cores. The runs completed with that setting.

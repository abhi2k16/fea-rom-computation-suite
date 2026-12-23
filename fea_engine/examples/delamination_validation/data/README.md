# Test data

The CSV files are not tracked by git (`*.csv` is in `.gitignore`). To run `run_validation.py carbon` on a fresh clone, download the supplementary
data from the link below and copy its `specimen_*.csv` files here. `run_validation.py peek` needs no files.

- `specimen_*.csv`: load, deflection (and crack length in the `_2` files) of DCB, ENF and MMB tests on HTS45/LY556 carbon/epoxy.
  Source: T. Bru, P. Hellstrom, R. Gutkin, D. Ramantani, G. Peterson, "Characterisation of the mechanical and fracture properties of a uni-weave
  carbon fibre/epoxy non-crimp fabric composite", Data in Brief 6 (2016) 680-695, https://pmc.ncbi.nlm.nih.gov/articles/PMC4773377/.
  Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The files are unchanged copies of the supplementary data; `specimen_dcb4_1.csv`
  is left out because it is identical to `specimen_dcb3_1.csv`.
- The AS4/PEEK numbers in `materials.py` are from Camanho and Davila, NASA/TM-2002-211737 (2002), Tables 2-5; the bending stiffness and the lever weight are from Reeder, NASA TM 104210 (1992).

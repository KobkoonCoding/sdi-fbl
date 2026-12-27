# SDI-FBL

Python code for the numerical experiments of the paper

> K. Janngam and S. Suantai, *A double-inertial forward-backward method with closed-form parameters for non-Lipschitz gradients*, 2026.

SDI-FBL solves

$$\min_x \ f(x) + g(x),$$

where $f$ and $g$ are convex and the gradient of $f$ is not assumed to be Lipschitz continuous. The method uses one gradient and one proximal step per iteration, a linesearch, and two inertial terms. The two inertial parameters solve a 2 x 2 linear system with known entries. For quadratic $f$ and $g = 0$, this gives the conjugate gradient method. See `sdi_fbl` in `code/methods.py`.

## Usage

The code needs Python 3.12 or later.

```bash
pip install -r requirements.txt
python code/make_outputs.py results rebuilt
```

The second command makes the tables and figures of Section 6 from the stored results and writes them to `rebuilt/`. To run the experiments again with 8 processes:

```bash
python code/run.py 8 new_results
```

All runs together need about one core hour. A single instance is checked with `python code/check_one.py results`.

## Files

- `code/methods.py`: SDI-FBL and the methods that it is compared with
- `code/problems.py`: the example in $\ell^2$, classification with the exponential loss, and deblurring
- `code/run.py`, `code/make_outputs.py`: runs, tables and figures
- `results/`: stored results
- `generated/`: tables and figures of the paper
- `NOTES.md`: computing times, further results, choice of the parameters, and all commands

## Data

The [breast cancer](https://doi.org/10.24432/C5DW2B), [diabetes](https://doi.org/10.24432/C5VG8H) and [liver](https://doi.org/10.24432/C5D02C) data are from the UCI Machine Learning Repository. The chest X-ray images are from [MedMNIST+](https://doi.org/10.5281/zenodo.10519652) and go back to [Kermany et al.](https://doi.org/10.17632/rscbjbr9sj.3) All of them are under CC BY 4.0.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{janngam2026sdifbl,
  author = {Janngam, Kobkoon and Suantai, Suthep},
  title  = {A double-inertial forward-backward method with closed-form parameters for non-Lipschitz gradients},
  year   = {2026},
  note   = {Manuscript}
}
```

The code is archived at https://doi.org/10.5281/zenodo.25634014.

## License

MIT, see `LICENSE`. The data keep the licenses of their sources.

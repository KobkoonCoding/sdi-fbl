"""Tables, figures and numbers from the results of run.py. Usage: python make_outputs.py <results folder> <output folder>

tab_example.tex, tab_applications.tex  products with A and A* until the relative gap (F(x_n) - min F)/(F(x_0) - min F) is at most 1e-3 or 1e-6
                                       and stays there; median over the instances; a dash if at least half of the runs do not reach it
tab_ablation.tex                       products relative to SDI-FBL, geometric mean over the instances and the two gaps;
                                       a gap that is not reached counts as twice the largest number of products
fig_example.pdf, fig_applications.pdf  smallest relative gap so far against the number of products, geometric mean over the instances
numbers.json                           all entries of the tables and the numbers for the text
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GAPS = (1e-3, 1e-6)
MAX_PRODUCTS = 10000
EXAMPLE = {"l2": r"Example, $\gamma=0.9$", "l2hard": r"Example, $\gamma=0.97$"}
APPLICATIONS = {"wdbc": "Breast cancer", "diabetes": "Diabetes", "ilpd": "Liver", "deblur": "Deblurring"}
PROBLEMS = {**EXAMPLE, **APPLICATIONS}
METHODS = {"sdi_fbl": "SDI-FBL", "fista_restart": "FISTA with restart", "adapgm": "adaPGM", "lu_mei": "Lu and Mei", "method3": "Method 3"}
ABLATION = {"sdi_fbl": "SDI-FBL", "without_second_term": r"without the second inertial term ($\mu_n=0$)",
            "without_first_term": r"without the first inertial term ($\theta_n=0$)"}
STYLE = {"sdi_fbl": ("#0072B2", "-", 2.0), "fista_restart": ("#D55E00", (0, (6, 1.5)), 1.4), "adapgm": ("#009E73", (0, (1, 1)), 1.4),
         "lu_mei": ("#CC79A7", (0, (4, 1.2, 1, 1.2)), 1.4), "method3": ("#E69F00", (0, (3, 1, 1, 1, 1, 1)), 1.4)}
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})


def problem_of(tag: str) -> str:
    return tag.split("_")[1] if tag.startswith("exp") else tag.split("_")[0]


class Results:
    def __init__(self, folder: pathlib.Path) -> None:
        self.reference = {"_".join(map(str, r["instance"])): r for r in json.loads((folder / "reference.json").read_text())}
        self.runs = {tuple(f.stem.split("__")): dict(np.load(f)) for f in sorted(folder.glob("*__*.npz"))}
        self.minimum = {t: min([r["minimum"]] + [float(np.nanmin(z["F"])) for (s, _), z in self.runs.items() if s == t]) for t, r in self.reference.items()}

    def tags(self, problem: str) -> list[str]:
        return [t for t in self.reference if problem_of(t) == problem]

    def gap(self, tag: str, method: str) -> np.ndarray:
        F = self.runs[tag, method]["F"]
        return (F - self.minimum[tag]) / (F[0] - self.minimum[tag])

    def products(self, tag: str, method: str, level: float) -> float:
        """Number of products after which the relative gap is at most `level` for the rest of the run."""
        above = np.nonzero(~(self.gap(tag, method) <= level))[0]
        k = int(above[-1]) + 1 if len(above) else 0
        p = self.runs[tag, method]["products"]
        return float(p[k]) if k < len(p) else np.inf

    def median(self, problem: str, method: str, level: float) -> float:
        return float(np.median([self.products(t, method, level) for t in self.tags(problem)]))

    def mean(self, problem: str, method: str) -> float:
        v = [min(self.products(t, method, level), 2 * MAX_PRODUCTS) for t in self.tags(problem) for level in GAPS]
        return float(np.exp(np.mean(np.log(v))))


def text(v: float) -> str:
    return "--" if not np.isfinite(v) else f"{v:.0f}" if v == int(v) else f"{v:.1f}"


def main_table(R: Results, problems: dict) -> str:
    best = {(q, s): min(R.median(q, m, s) for m in METHODS) for q in problems for s in GAPS}
    lines = [r"\begin{tabular}{@{}l" + "rr" * len(problems) + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{name}}}" for name in problems.values()) + r"\\",
             "".join(rf"\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(len(problems))),
             "Method & " + " & ".join(["$10^{-3}$ & $10^{-6}$"] * len(problems)) + r"\\", r"\midrule"]
    for m, name in METHODS.items():
        row = []
        for q in problems:
            for s in GAPS:
                v = R.median(q, m, s)
                row.append(rf"\textbf{{{text(v)}}}" if v == best[q, s] < np.inf else text(v))
        lines.append(name.replace(" 3", "~3") + " & " + " & ".join(row) + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def ablation_table(R: Results) -> tuple[str, dict]:
    mean = {m: {q: R.mean(q, m) for q in PROBLEMS} for m in ABLATION}
    total = {m: float(np.exp(np.mean([np.log(v) for v in mean[m].values()]))) for m in ABLATION}
    head = ["$0.9$", "$0.97$", "Breast c.", "Diabetes", "Liver", "Deblurring", "All"]
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule", "Version & " + " & ".join(head) + r"\\", r"\midrule"]
    lines += [name + " & " + " & ".join(f"{mean[m][q] / mean['sdi_fbl'][q]:.2f}" for q in PROBLEMS) + f" & {total[m] / total['sdi_fbl']:.2f}" + r"\\"
              for m, name in ABLATION.items()]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]), total


def curves(ax, R: Results, problem: str, right: float) -> None:
    grid = np.linspace(1, right, 600)
    for m in METHODS:
        rows = []
        for t in R.tags(problem):
            g = np.maximum(np.minimum.accumulate(R.gap(t, m)), 1e-12)
            rows.append(np.log10(g[np.maximum(np.searchsorted(R.runs[t, m]["products"], grid, side="right") - 1, 0)]))
        color, dash, width = STYLE[m]
        ax.semilogy(grid, 10 ** np.mean(rows, 0), color=color, ls=dash, lw=width, label=METHODS[m], zorder=3 if m == "sdi_fbl" else 2)
    ax.set(xlim=(0, right), ylim=(1e-9, 1.5), xlabel="Products with $A$ and $A^*$")
    ax.set_yticks([1, 1e-3, 1e-6, 1e-9])
    ax.minorticks_off()
    ax.grid(axis="y", color="#e7e7e7", lw=0.5)
    ax.locator_params(axis="x", nbins=5)


def finish(fig, axes, path: pathlib.Path, columns: int) -> None:
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=columns, frameon=False, fontsize=7.5, handlelength=2.8, columnspacing=1.4)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=170)
    plt.close(fig)


def right_end(R: Results, problem: str) -> float:
    """The range in which the second fastest method reaches the gap 1e-6, or the budget."""
    v = sorted(R.median(problem, m, 1e-6) for m in METHODS)[1]
    return float(min(2.0 * v, MAX_PRODUCTS))


def main() -> None:
    R, out = Results(pathlib.Path(sys.argv[1])), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_example.tex").write_text(main_table(R, EXAMPLE))
    (out / "tab_applications.tex").write_text(main_table(R, APPLICATIONS))
    ablation, total = ablation_table(R)
    (out / "tab_ablation.tex").write_text(ablation)

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.5))
    fig.subplots_adjust(left=0.095, right=0.98, top=0.91, bottom=0.3, wspace=0.36)
    for ax, (q, name), letter in zip(axes, EXAMPLE.items(), "ab"):
        curves(ax, R, q, right_end(R, q))
        ax.set_title(f"({letter}) {name}")
    axes[0].set_ylabel("Relative gap")
    for q, dash in zip(EXAMPLE, ("-", (0, (6, 1.5)))):
        t = R.tags(q)[0]
        v = R.runs[t, "sdi_fbl"]["F"] - R.minimum[t]
        n = np.arange(len(v))
        k = np.nonzero(v <= 1e-9 * v[0])[0][0]
        axes[2].loglog(n[1:k], n[1:k] * v[1:k], color=STYLE["sdi_fbl"][0], ls=dash, lw=1.4, label=EXAMPLE[q].split(", ")[1])
    axes[2].set(title=r"(c) $n\,(F(x_n)-\min F)$", xlabel="Iteration $n$")
    axes[2].minorticks_off()
    axes[2].grid(axis="y", color="#e7e7e7", lw=0.5)
    axes[2].legend(frameon=False, fontsize=7, handlelength=3)
    finish(fig, axes, out / "fig_example.pdf", 5)

    fig, axes = plt.subplots(2, 2, figsize=(6.1, 4.5))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.17, hspace=0.45, wspace=0.22)
    axes = axes.ravel()
    for ax, (q, name), letter in zip(axes, APPLICATIONS.items(), "abcd"):
        curves(ax, R, q, right_end(R, q))
        ax.set_title(f"({letter}) {name}")
    axes[0].set_ylabel("Relative gap")
    axes[2].set_ylabel("Relative gap")
    finish(fig, axes, out / "fig_applications.pdf", 5)

    entries = {q: {m: {str(s): R.median(q, m, s) for s in GAPS} for m in (*METHODS, *ABLATION)} for q in PROBLEMS}
    missed = {q: {m: {str(s): sum(not np.isfinite(R.products(t, m, s)) for t in R.tags(q)) for s in GAPS} for m in (*METHODS, *ABLATION)} for q in PROBLEMS}
    first = {q: {str(s): sum(R.products(t, "sdi_fbl", s) <= min(R.products(t, m, s) for m in METHODS) for t in R.tags(q)) for s in GAPS} for q in PROBLEMS}
    per = {q: [float(np.median([R.runs[t, "sdi_fbl"][k][-1] / len(R.runs[t, "sdi_fbl"]["step"]) if k == "products" else
                                R.runs[t, "sdi_fbl"][k] / len(R.runs[t, "sdi_fbl"]["step"]) for t in R.tags(q)])) for k in ("products", "values")] for q in PROBLEMS}
    error = {q: max(R.reference[t]["error"] / (R.runs[t, "sdi_fbl"]["F"][0] - R.minimum[t]) for t in R.tags(q)) for q in PROBLEMS}
    below = max((R.reference[t]["minimum"] - R.minimum[t]) / (R.runs[t, "sdi_fbl"]["F"][0] - R.minimum[t]) for t in R.reference)
    quality = {q: float(np.mean([R.reference[t]["quality"] for t in R.tags(q)])) for q in APPLICATIONS}
    start = float(np.mean([R.reference[t]["start"] for t in R.tags("deblur")]))
    numbers = dict(median_products=entries, runs_that_miss_the_gap=missed, instances={q: len(R.tags(q)) for q in PROBLEMS}, instances_with_sdi_fbl_first=first,
                   products_and_values_of_f_per_iteration=per, ablation_geometric_mean_products=total, relative_duality_gap_of_min_F=error,
                   largest_relative_improvement_of_min_F_by_a_run=below, accuracy_or_psnr_at_the_solution=quality, psnr_of_the_data=start)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1).replace("Infinity", "null"))
    for name in ("tab_example", "tab_applications", "tab_ablation"):
        print((out / f"{name}.tex").read_text())


if __name__ == "__main__":
    main()

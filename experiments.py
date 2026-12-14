import random
import statistics
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from genetic import GAParams, GeneticAlgorithm, evaluate
from memetic import MAParams, MemeticAlgorithm
from puzzle_generator import generate

OUT = Path(__file__).parent / "results"
PUZZLES_PER_SIZE = 3
SEEDS = (1, 2)
TIME_LIMIT = 20
GA_SIZE, MA_SIZE = 5, 7  # MA solves 5x5 in ~1 generation, so its settings are compared on a harder size
GA_BASE = GAParams(max_generations=300)
MA_BASE = MAParams(max_generations=300)

# (title, solver, size, base params, field, values) — one factor varied at a time
EXPERIMENTS = [
    ("Parent selection", GeneticAlgorithm, GA_SIZE, GA_BASE, "selection", ["tournament", "roulette", "rank"]),
    ("Crossover", GeneticAlgorithm, GA_SIZE, GA_BASE, "crossover", ["uniform", "one_point", "two_point"]),
    ("Mutation", GeneticAlgorithm, GA_SIZE, GA_BASE, "mutation", ["swap", "scramble", "inversion"]),
    ("Population size (GA)", GeneticAlgorithm, GA_SIZE, GA_BASE, "population_size", [50, 100, 200, 400]),
    ("Survivor selection", GeneticAlgorithm, GA_SIZE, GA_BASE, "survivor", ["generational", "mu_plus_lambda"]),
    ("Elitism", GeneticAlgorithm, GA_SIZE, GA_BASE, "elitism_count", [0, 2, 10]),
    ("Local-search rate", MemeticAlgorithm, MA_SIZE, MA_BASE, "local_search_rate", [0.0, 0.1, 0.5, 1.0]),
    ("Local-search iterations", MemeticAlgorithm, MA_SIZE, MA_BASE, "local_search_iterations", [1, 5, 10, 20]),
    ("Population size (MA)", MemeticAlgorithm, MA_SIZE, MA_BASE, "population_size", [20, 60, 200]),
]
HEADER = ["setting", "solved", "final fitness", "generations", "evaluations", "time (s)"]


# Input: size | Output: list of cages — the same fixed puzzles on every run
def puzzles(size):
    result = []
    for i in range(PUZZLES_PER_SIZE):
        random.seed(1000 * size + i)
        result.append(generate(size)[0])
    return result


# Input: histories | Output: list — mean best fitness per generation (finished runs hold their last value)
def mean_curve(histories):
    length = max(map(len, histories))
    return [statistics.mean(h[min(g, len(h) - 1)] for h in histories) for g in range(length)]


# Input: solver class, size, params | Output: dict of averaged stats over every puzzle and seed
def run_config(solver_class, size, params):
    reports = [evaluate(size, cages, solver_class, replace(params, seed=seed), TIME_LIMIT)
               for cages in puzzles(size) for seed in SEEDS]
    return {
        "success": sum(r["correct"] for r in reports) / len(reports),
        "fitness": statistics.mean(r["fitness"] for r in reports),
        "generations": statistics.mean(r["generations"] for r in reports),
        "evaluations": statistics.mean(r["evaluations"] for r in reports),
        "time": statistics.mean(r["time"] for r in reports),
        "curve": mean_curve([r["solver"].history for r in reports]),
    }


# Input: title, curves (label -> list), file name | Output: none — saves a best-fitness-per-generation chart
def plot_curves(title, curves, file_name):
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for label, curve in curves.items():
        axis.plot(curve, label=label)
    axis.set_title(title)
    axis.set_xlabel("generation")
    axis.set_ylabel("mean best fitness (0 = solved)")
    axis.legend()
    figure.savefig(OUT / file_name, dpi=120)
    plt.close(figure)


# Input: header, rows | Output: markdown table lines
def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows]


# Input: label, stats | Output: one table row of the averaged stats
def stats_row(label, stats):
    return [label, f"{stats['success']:.0%}", f"{stats['fitness']:.3f}", f"{stats['generations']:.1f}",
            f"{stats['evaluations']:,.0f}", f"{stats['time']:.2f}"]


# Input: none | Output: markdown lines — GA vs MA (local search on/off) on 5x5..7x7
def ga_vs_ma():
    rows, curves = [], {}
    for name, solver_class, base in (("GA", GeneticAlgorithm, GA_BASE), ("MA", MemeticAlgorithm, MA_BASE)):
        for size in (5, 6, 7):
            stats = run_config(solver_class, size, base)
            curves[f"{name} {size}x{size}"] = stats["curve"]
            rows.append(stats_row(f"{name} {size}x{size}", stats))
            print(f"{name} {size}x{size}: solved {stats['success']:.0%}")
    plot_curves("GA vs MA - best fitness per generation", curves, "ga_vs_ma.png")
    return ["## GA vs MA (effect of local search)", ""] + table(HEADER, rows) + ["", "![GA vs MA](ga_vs_ma.png)", ""]


# Input: one EXPERIMENTS entry | Output: markdown lines — table and chart for that factor
def experiment(title, solver_class, size, base, field, values):
    curves, rows = {}, []
    for value in values:
        stats = run_config(solver_class, size, replace(base, **{field: value}))
        curves[f"{field}={value}"] = stats["curve"]
        rows.append(stats_row(str(value), stats))
        print(f"{title} {value}: solved {stats['success']:.0%}")
    file_name = f"{field}_{solver_class.__name__}.png"
    plot_curves(title, curves, file_name)
    return ([f"## {title} ({solver_class.__name__}, {size}x{size})", ""] + table(HEADER, rows)
            + ["", f"![{title}]({file_name})", ""])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    lines = ["# Experiment results", "",
             f"Each row is the mean of {PUZZLES_PER_SIZE} puzzles x {len(SEEDS)} seeds, "
             f"max {GA_BASE.max_generations} generations, {TIME_LIMIT}s limit per run.", ""]
    lines += ga_vs_ma()
    for entry in EXPERIMENTS:
        lines += experiment(*entry)
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"saved to {OUT}")

# KenKen Puzzle Solver — Backtracking, Genetic Algorithm and Memetic Algorithm

A desktop application (Python 3 + Tkinter + Matplotlib) that solves N×N KenKen puzzles (3×3 to 6×6 in the
GUI) with three independently implemented AI algorithms, lets you watch the search, and compares the
algorithms using **real measurements**.

It builds on the original prototype (puzzle generator, cage tuples, simple GUI). The prototype's
"backtracking" was actually a breadth-first search, so it was replaced by a genuine depth-first
backtracking solver with MRV, forward checking and constraint propagation; the GA and MA are new.

## 1. Project overview

| Algorithm | Type | Guarantee |
|---|---|---|
| Backtracking Search | exact, constraint-based | finds a solution or proves there is none |
| Genetic Algorithm (GA) | stochastic, evolutionary | may fail within its limits |
| Memetic Algorithm (MA) | GA + local search | may fail within its limits |

The three solvers share only the puzzle model, the validator and the base class (timing, pause/stop). The GA and
MA never call the backtracking solver. **Success is decided only by the full validator**
(`core/validator.py: is_valid_solution`): no algorithm can report "solved" for a grid that breaks a rule.

## 2. KenKen rules

* The grid is N×N and every cell holds a digit 1..N.
* No digit repeats in a row or in a column.
* The grid is partitioned into **cages** (orthogonally connected cell groups). Each has a target and an operation:
  `+` and `×` use all cage values; `-` and `÷` have exactly two cells and ignore their order
  (`|a−b|`, and `max/min` with exact integer division); a single-cell cage must equal its target.
* A digit may repeat inside a cage only if the cells share neither a row nor a column.

## 3. Technologies

Python 3.10+, Tkinter (GUI), Matplotlib (charts), pytest (tests). No external solving libraries.

## 4. Installation

```bash
pip install -r requirements.txt
# Tkinter ships with Python on Windows/macOS. On Debian/Ubuntu: sudo apt install python3-tk
```

## 5. Running

```bash
python main.py                      # graphical application
python main.py --cli --sample 3     # headless: all three algorithms on the 6x6 sample
python main.py --cli --algorithm ma --sample 2 --time-limit 20
python -m pytest -q                 # automated tests (GUI tests are skipped without a display)
python tools/benchmark.py 10 10     # repeated-run benchmark (10 runs, 10 s limit)
python tools/generate_samples.py    # regenerate the verified sample puzzles
```

Layout: **Solve** tab (grid, algorithm, parameters, Start/Pause/Stop/Reset, status, log),
**Puzzle Editor** tab, **Performance** tab (table, charts, repeated experiments).

## 6. Entering a puzzle

1. Open the **Puzzle Editor** tab, choose a size (3–6) and press *New blank puzzle* (or load a sample).
2. Click or drag over cells to select them (grey cells are not in any cage yet).
3. Choose an operation and type the target, then *Add cage* (or press Enter). One selected cell makes a single-cell
   cage (target = the digit).
4. Repeat until every cell is covered. Click a caged cell to select its cage in the list, then *Delete selected cage*.
5. *Validate* shows clear messages (overlapping cages, missing cells, disconnected cage, impossible target, no
   solution...). *Use in solver* validates and sends the puzzle to the Solve tab. Puzzles can be saved/opened as JSON.

Cage borders are thick lines; the target and operation are drawn in each cage's top-left cell.

## 7. Backtracking Search (`algorithms/backtracking.py`)

Depth-first search from an empty grid. At every step:
1. **MRV**: choose the unassigned cell with the fewest candidate digits (ties: most unassigned row/column peers).
2. Try each candidate; first check row, column and cage constraints (`ConstraintModel.assignment_consistent`).
3. **Forward checking + propagation**: remove the digit from row/column peers; make the touched cage arc-consistent
   against its pre-computed list of satisfying value tuples; singletons propagate further. An empty domain
   (wipe-out) fails the branch immediately.
4. If a value fails it is undone (a *backtrack*) and the next is tried. Stops at the first complete assignment.

Complexity: worst case O(N^(N²)) time, but pruning removes almost everything in practice; O(N²) memory per level,
depth ≤ N². Visualisation: each assignment (green) and backtrack (red) is drawn, with the cage being evaluated in yellow.

## 8. Genetic Algorithm (`algorithms/genetic_algorithm.py`)

* **Chromosome** (§10): N rows, each a permutation of 1..N, so rows are valid by construction.
* **Population**: random row permutations, duplicates avoided; size configurable.
* **Selection**: tournament (size k, default 3) — cheap, no fitness scaling, pressure tuned by one number.
* **Crossover** (rate default 0.9): *uniform row crossover* — each child row is copied whole from one parent, so
  children are always valid chromosomes.
* **Mutation**: for each row, with probability `mutation_rate` swap two values in it.
* **Elitism**: the best `elitism_count` individuals are copied unchanged.
* **Diversity rescue**: after `stagnation_limit` (default 20) generations without improvement, half the population
  (never the elites) is replaced by fresh random individuals. In a parameter sweep on the 6×6 sample this raised the
  MA success rate from 4/10 to 7/10; it is used identically by GA and MA. Set it to 0 to disable.
* **Stop**: validated perfect solution, max generations, time limit, or Stop.

Complexity: one generation is O(P·(N²+C)) for P individuals and C cages; memory O(P·N²); the search space is (N!)^N.

## 9. Memetic Algorithm (`algorithms/memetic_algorithm.py`)

The MA subclasses the GA: same selection, crossover, mutation and elitism, plus **local search** applied to a
fraction (`local_search_rate`) of the offspring each generation. The improved genes replace the offspring's genes
(Lamarckian learning). Differences from the GA: local search, a smaller default population (60 vs 200) because each
individual is stronger, and its own metrics.

### Local search
Steepest-descent hill climbing over row swaps:
1. Find *conflicted cells*: cells in a column with a repeated digit or in a violated cage.
2. Neighbours = swaps of two values within a row where at least one cell is conflicted (rows stay permutations).
3. Evaluate each neighbour with a cheap delta evaluation and apply the best swap if it strictly lowers the penalty.
4. Repeat up to `local_search_iterations` times, or until a local optimum.

Counters: *Local Search Operations* = neighbour swaps evaluated; `extra` also holds the number of refined individuals
and improving moves applied. Neighbour evaluations are also counted in *Fitness Evaluations*.

## 10. Chromosome representation

`genes[r]` is row r, a permutation of 1..N. A chromosome is a complete candidate grid. Crossover and mutation
preserve the permutation property (tests check this), so the search only has to fix columns and cages.

## 11. Fitness function (`core/fitness.py`)

A **penalty — lower is better, 0 is perfect**:

```
fitness = 1.0 · (repeated digits over all columns)
        + Σ over violated cages [ 1.0 + 0.5 · d ],   d = |result − target| / max(result, target)  ∈ [0, 1)
```
The fixed 1.0 per violated cage makes the violation count dominate; `d` gives a gradient (7 instead of 8 is
cheaper than 2 instead of 12). It is exactly 0 only when there are no violations (a test confirms
`fitness == 0 ⇔ validator accepts` on random chromosomes). Division with a non-exact quotient uses the real ratio for `d`.
"Final constraint violations" in the table = repeated row digits + repeated column digits + unsatisfied cages (0 for a solution).

## 12. Performance metrics

Execution time excludes animation delays and pauses. Backtracking: explored nodes (attempted assignments), backtracks,
constraint checks (individual row/column/cage evaluations). GA/MA: generations, fitness evaluations, best fitness per
generation. MA also: local-search operations. Metrics that don't apply are shown as **N/A**; "Explored Nodes" is N/A for
GA/MA (they do not search a tree; compare *Fitness Evaluations* instead).

**Fair comparison.** "Run all three" gives every algorithm the same puzzle and the same time limit (default 30 s), with no
animation. Differences in stopping conditions: Backtracking also stops when the space is exhausted; GA/MA also stop at their
max-generation limit (default 1000). Parameters default to different values (GA population 200, MA 60) and are editable.
The *Repeated experiment* runs GA and MA with seeds 0..n−1 and charts success rates.

## 13. Measured comparison

Benchmark (`python tools/benchmark.py 10 10`, default parameters, seeds 0–9, 10 s limit per run, on the machine this project
was developed on; your timings will differ):

| Puzzle | Backtracking | GA (solved, mean time, mean gens) | MA (solved, mean time, mean gens) |
|---|---|---|---|
| 3×3 Starter | 1/1, 0.25 ms | 10/10, 3.8 ms, 0 | 10/10, 3.0 ms, 1 |
| 4×4 Classic | 1/1, 0.29 ms | 7/10, 709 ms, 424 | 10/10, 34.5 ms, 6 |
| 5×5 Challenge | 1/1, 0.97 ms | 0/10, 1.86 s, 1000 | 10/10, 376 ms, 51 |
| 6×6 Expert | 1/1, 4.7 ms | 1/10, 2.06 s, 905 | 7/10, 4.45 s, 388 |

Backtracking solves every sample in a few milliseconds or less. The GA often stalls in a local optimum on larger puzzles; the MA's local search makes it
considerably more reliable and needs far fewer generations (but more evaluations per generation). The MA is not
perfect on the hardest sample, and neither evolutionary method matches Backtracking's speed or its guarantee.

## 14. Project structure

```
main.py                      entry point (GUI or --cli)
models/    puzzle.py cage.py solution.py              data classes (Cage arithmetic lives in Cage)
core/      constraints.py validator.py fitness.py puzzle_loader.py puzzle_generator.py
algorithms/ base_solver.py backtracking.py genetic_algorithm.py memetic_algorithm.py
gui/       main_window.py puzzle_editor.py visualization.py performance_dashboard.py theme.py
utils/     metrics.py helpers.py
tests/     test_validator.py test_backtracking.py test_genetic_algorithm.py test_memetic_algorithm.py test_gui_smoke.py
data/sample_puzzles.json     3x3, 4x4, 5x5, 6x6 puzzles (each verified: stored solution is valid AND unique)
tools/     generate_samples.py benchmark.py
```
Threading: solvers run in a worker thread and only push events onto a `queue.Queue`; the Tk main thread drains it every 30 ms,
so the GUI never freezes and widgets are only touched from the main thread. Pause/Stop use thread events checked by the solvers.

## 15. Tests

`python -m pytest -q` covers: row/column uniqueness, cage arithmetic (incl. order-independent `-`/`÷`, exact division, single
cells, repeats inside cages), puzzle validation (invalid cages, impossible targets, overlaps, missing cells, disconnected cages,
unsolvable puzzles), verified unique samples, backtracking correctness/statistics/pruning/control, GA chromosome, crossover,
mutation, fitness and reproducibility, MA local-search improvement and MA-vs-GA behaviour, and a GUI smoke test.

## 16. Known limitations

* GA and MA are stochastic and can fail within their limits (the GA especially on 5×5/6×6); the app then shows the best
  candidate and its violations, never a false "solved".
* `-` and `÷` cages must have exactly 2 cells (standard KenKen). Cages must be connected.
* The GUI supports sizes 3–6 (the model and validator accept 3–9; large sizes may be slow for GA/MA).
* Generated puzzles are made unique when possible; after many attempts a non-unique (still solvable) puzzle is returned and labelled.
* Tuned defaults come from a limited sweep on the 6×6 sample, not an exhaustive study.
* The Pause button works for single runs only (not "Run all"/repeated experiments, which can be stopped).

import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import backtracking
import genetic
import memetic
import puzzle_generator

TIME_LIMIT = 30  # seconds, GA/MA only
STEP_MS = 3  # delay between animation frames (lower = faster)

SOLVERS = {
    "Backtracking (BFS)": lambda size, cages, params: backtracking.evaluate(size, cages),
    "Genetic Algorithm": lambda size, cages, params: genetic.evaluate(size, cages, params=params, time_limit=TIME_LIMIT),
    "Memetic Algorithm": lambda size, cages, params: memetic.evaluate(size, cages, params, time_limit=TIME_LIMIT),
}
# (attribute, label, type) of each hyperparameter field
GA_FIELDS = [("population_size", "Population size", int), ("max_generations", "Max generations", int),
             ("crossover_rate", "Crossover rate (0-1)", float), ("mutation_rate", "Mutation rate per row (0-1)", float),
             ("elitism_count", "Elitism count", int), ("tournament_size", "Tournament size", int),
             ("stagnation_limit", "Stagnation limit (0=off)", int), ("seed", "Random seed (blank = random)", int)]
MA_FIELDS = GA_FIELDS + [("local_search_iterations", "Local-search iterations", int),
                         ("local_search_rate", "Local-search rate (0-1)", float)]
PARAMS = {"Genetic Algorithm": (genetic.GAParams, GA_FIELDS), "Memetic Algorithm": (memetic.MAParams, MA_FIELDS)}
SHORT = {"Backtracking (BFS)": "Backtracking", "Genetic Algorithm": "GA", "Memetic Algorithm": "MA"}
COLORS = {"Backtracking (BFS)": "#4C72B0", "Genetic Algorithm": "#DD8452", "Memetic Algorithm": "#55A868"}
CELL = 60
PAD = 10


# Input: index | Output: pixel position of that grid line
def position(index):
    return PAD + index * CELL


# Input: params class, field | Output: default value as text ("" for None)
def default_text(cls, field):
    value = getattr(cls(), field)
    return "" if value is None else str(value)


# Input: field, label, kind, text | Output: parsed value — raises ValueError with a readable message
def parse_field(field, label, kind, text):
    if field == "seed" and not text:
        return None
    try:
        return kind(text)
    except ValueError:
        raise ValueError(f"{label} must be a {'whole number' if kind is int else 'number'} (got '{text}').") from None


# Input: cages | Output: dict (row, column) -> cage index
def cage_lookup(cages):
    return {cell: index for index, (_, _, cells) in enumerate(cages) for cell in cells}


# Input: result | Output: "nodes" for backtracking, "evaluations" for GA/MA
def effort(result):
    return result.get("nodes", result.get("evaluations", 0))


# Input: result | Output: text — the algorithm-specific numbers of a run
def details(result):
    if "nodes" in result:
        return f"nodes: {result['nodes']} | backtracks: {result['backtracks']}"
    return (f"generations: {result['generations']} | evaluations: {result['evaluations']} | "
            f"best fitness: {result['fitness']:.3f}")


# Input: name, size, result | Output: text — one-line summary of a run
def summary(name, size, result):
    return (f"{name} | {size}x{size} | time: {result['time'] * 1000:.1f} ms | "
            f"{details(result)} | correct: {'YES' if result['correct'] else 'NO'}")


# Input: axis, labels, colors, results | Output: none — bar chart of run times
def plot_time(axis, labels, colors, results):
    bars = axis.bar(labels, [r["time"] * 1000 for r in results], color=colors)
    axis.bar_label(bars, labels=[f"{r['time'] * 1000:.1f} ms\n{'solved' if r['correct'] else 'failed'}"
                                 for r in results])
    axis.set_yscale("log")
    axis.margins(y=0.25)
    axis.set_title("Execution time")
    axis.set_ylabel("milliseconds")


# Input: axis, labels, colors, results | Output: none — bar chart of nodes / evaluations
def plot_effort(axis, labels, colors, results):
    bars = axis.bar(labels, [max(effort(r), 1) for r in results], color=colors)
    axis.bar_label(bars, labels=[f"{effort(r):,}" for r in results])
    axis.set_yscale("log")
    axis.set_title("Search effort")
    axis.set_ylabel("nodes (BT) / fitness evaluations (GA, MA)")


# Input: axis, name, result | Output: none — line chart of one algorithm's best fitness per generation
def plot_fitness(axis, name, result):
    if result:
        axis.plot(result["solver"].history, color=COLORS[name])
    else:
        axis.text(0.5, 0.5, f"Run the {SHORT[name]} to see this", ha="center", va="center", transform=axis.transAxes)
    axis.set_title(f"{SHORT[name]} - best fitness per generation")
    axis.set_xlabel("generation")
    axis.set_ylabel("penalty (0 = solved)")


class App:
    # Input: root window | Output: none — builds the window and a first puzzle
    def __init__(self, root):
        self.root = root
        root.title("KenKen Solver")
        self.size_choice = tk.IntVar(value=4)
        self.algorithm = tk.StringVar(value="Backtracking (BFS)")
        self.animate = tk.BooleanVar(value=True)
        self.param_vars = {name: {field: tk.StringVar(value=default_text(cls, field)) for field, _, _ in fields}
                           for name, (cls, fields) in PARAMS.items()}
        self.job = None
        self.paused = False
        self.build_options()
        self.build_buttons()
        self.build_display()
        self.show_params()
        self.new_puzzle()

    # Input: none | Output: none — size, algorithm and animate controls
    def build_options(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Size:").pack(side="left")
        ttk.Spinbox(top, from_=3, to=9, width=3, textvariable=self.size_choice, state="readonly").pack(side="left", padx=5)
        ttk.Label(top, text="Algorithm:").pack(side="left")
        algorithms = ttk.Combobox(top, textvariable=self.algorithm, values=list(SOLVERS), state="readonly", width=20)
        algorithms.pack(side="left", padx=5)
        algorithms.bind("<<ComboboxSelected>>", lambda event: self.show_params())
        ttk.Checkbutton(top, text="Animate", variable=self.animate).pack(side="left")

    # Input: none | Output: none — the row of action buttons
    def build_buttons(self):
        buttons = ttk.Frame(self.root, padding=(8, 0))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="New Puzzle", command=self.new_puzzle).pack(side="left")
        ttk.Button(buttons, text="▶  Start", command=self.solve).pack(side="left", padx=5)
        self.pause_button = ttk.Button(buttons, text="⏸  Pause", command=self.toggle_pause)
        self.pause_button.pack(side="left")
        ttk.Button(buttons, text="■  Stop", command=self.stop).pack(side="left", padx=5)
        ttk.Button(buttons, text="↺  Reset", command=self.clear).pack(side="left")
        ttk.Button(buttons, text="Graphs", command=self.show_graphs).pack(side="left", padx=(15, 0))

    # Input: none | Output: none — parameter area, puzzle canvas and metrics line
    def build_display(self):
        self.param_box = ttk.Frame(self.root, padding=(8, 8, 8, 0))
        self.param_box.pack(fill="x")
        self.canvas = tk.Canvas(self.root, bg="white", highlightthickness=0)
        self.canvas.pack(padx=8, pady=8)
        self.metrics = ttk.Label(self.root, padding=8, font=("Consolas", 10))
        self.metrics.pack(fill="x")

    # Input: none | Output: none — shows the hyperparameter fields of the chosen algorithm
    def show_params(self):
        for widget in self.param_box.winfo_children():
            widget.destroy()
        name = self.algorithm.get()
        if name not in PARAMS:
            return  # backtracking has no hyperparameters
        for i, (field, label, _) in enumerate(PARAMS[name][1]):
            self.add_param_field(i, label, self.param_vars[name][field])

    # Input: index, label, variable | Output: none — one label + entry in a two-column grid
    def add_param_field(self, i, label, variable):
        row, column = i // 2, i % 2 * 2
        ttk.Label(self.param_box, text=label).grid(row=row, column=column, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.param_box, textvariable=variable, width=9).grid(
            row=row, column=column + 1, sticky="w", padx=(0, 18), pady=2)

    # Input: algorithm name | Output: params object or None — raises ValueError on bad input
    def read_params(self, name):
        if name not in PARAMS:
            return None
        cls, fields = PARAMS[name]
        values = {field: parse_field(field, label, kind, self.param_vars[name][field].get().strip())
                  for field, label, kind in fields}
        params = cls(**values)
        params.validate()
        return params

    # Input: none | Output: none — generates and draws a new puzzle
    def new_puzzle(self):
        self.stop()
        self.size = self.size_choice.get()
        self.cages, _ = puzzle_generator.generate(self.size)
        self.results = {}
        self.draw()
        self.metrics.config(text="New puzzle generated. Choose an algorithm and press Solve.")

    # Input: none | Output: none — draws the empty puzzle
    def draw(self):
        self.canvas.delete("all")
        self.canvas.config(width=self.size * CELL + 2 * PAD, height=self.size * CELL + 2 * PAD)
        self.draw_cells()
        self.draw_cage_borders()
        self.draw_cage_labels()
        self.create_value_texts()

    # Input: none | Output: none — thin outline of every cell
    def draw_cells(self):
        for row in range(self.size):
            for column in range(self.size):
                self.canvas.create_rectangle(position(column), position(row), position(column + 1),
                                             position(row + 1), outline="#ccc")

    # Input: none | Output: none — thick lines wherever two cells belong to different cages
    def draw_cage_borders(self):
        cage_of = cage_lookup(self.cages)
        for (row, column), cage_index in cage_of.items():
            left, right = position(column), position(column + 1)
            top, bottom = position(row), position(row + 1)
            if cage_of.get((row - 1, column)) != cage_index:
                self.canvas.create_line(left, top, right, top, width=3)
            if cage_of.get((row + 1, column)) != cage_index:
                self.canvas.create_line(left, bottom, right, bottom, width=3)
            if cage_of.get((row, column - 1)) != cage_index:
                self.canvas.create_line(left, top, left, bottom, width=3)
            if cage_of.get((row, column + 1)) != cage_index:
                self.canvas.create_line(right, top, right, bottom, width=3)

    # Input: none | Output: none — target and operation in each cage's first cell
    def draw_cage_labels(self):
        for operation, target, cells in self.cages:
            row, column = cells[0]
            self.canvas.create_text(position(column) + 4, position(row) + 3, text=f"{target}{operation}",
                                    anchor="nw", font=("Arial", 10, "bold"))

    # Input: none | Output: none — an empty text item per cell, kept in self.texts
    def create_value_texts(self):
        self.texts = [[self.canvas.create_text(position(column) + CELL / 2, position(row) + CELL / 2 + 6,
                                               font=("Arial", 20))
                       for column in range(self.size)]
                      for row in range(self.size)]

    # Input: row, column, value | Output: none — writes a value in a cell
    def set_cell(self, row, column, value):
        self.canvas.itemconfig(self.texts[row][column], text=value, fill="#1a7f37")

    # Input: none | Output: none — stops the animation and empties the grid
    def clear(self):
        self.stop()
        for row in range(self.size):
            for column in range(self.size):
                self.set_cell(row, column, "")

    # Input: none | Output: none — halts the animation on the current frame
    def stop(self):
        if self.job:
            self.root.after_cancel(self.job)
        self.job = None
        self.paused = False
        self.pause_button.config(text="⏸  Pause")

    # Input: none | Output: none — freezes a running animation
    def pause(self):
        self.root.after_cancel(self.job)
        self.job = None
        self.paused = True
        self.pause_button.config(text="▶  Resume")

    # Input: none | Output: none — continues a paused animation
    def resume(self):
        self.paused = False
        self.pause_button.config(text="⏸  Pause")
        self.step()

    # Input: none | Output: none — pause if running, resume if paused
    def toggle_pause(self):
        if self.job:
            self.pause()
        elif self.paused:
            self.resume()

    # Input: none | Output: none — opens a window charting the last run of each algorithm on this puzzle
    def show_graphs(self):
        if not self.results:
            messagebox.showinfo("Graphs", "Run at least one algorithm on this puzzle first.")
            return
        names = [name for name in SOLVERS if name in self.results]
        labels = [SHORT[name] for name in names]
        colors = [COLORS[name] for name in names]
        results = [self.results[name] for name in names]

        figure = Figure(figsize=(12, 8), dpi=100, layout="constrained")
        (time_ax, effort_ax), (ga_ax, ma_ax) = figure.subplots(2, 2)
        plot_time(time_ax, labels, colors, results)
        plot_effort(effort_ax, labels, colors, results)
        plot_fitness(ga_ax, "Genetic Algorithm", self.results.get("Genetic Algorithm"))
        plot_fitness(ma_ax, "Memetic Algorithm", self.results.get("Memetic Algorithm"))
        self.open_figure(figure)

    # Input: figure | Output: none — shows a matplotlib figure in a new window
    def open_figure(self, figure):
        window = tk.Toplevel(self.root)
        window.title(f"Performance graphs - {self.size}x{self.size}")
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # Input: none | Output: none — runs the chosen algorithm and shows its result
    def solve(self):
        name = self.algorithm.get()
        try:
            params = self.read_params(name)
        except ValueError as error:
            messagebox.showerror("Invalid parameter", str(error))
            return
        self.clear()
        result = SOLVERS[name](self.size, self.cages, params)
        self.results[name] = result
        self.metrics.config(text=summary(name, self.size, result))
        self.play(result)

    # Input: result | Output: none — animates the search path, or shows the final grid
    def play(self, result):
        if self.animate.get():
            self.path, self.index = result["path"], 0
            self.step()
        else:
            self.show_grid(result["solution"] or result["path"][-1])

    # Input: grid | Output: none — writes every value of the grid (0 shows as blank)
    def show_grid(self, grid):
        for row in range(self.size):
            for column in range(self.size):
                value = grid[row][column]
                self.set_cell(row, column, value if value else "")

    # Input: none | Output: none — shows the next animation frame and schedules the one after
    def step(self):
        if self.index >= len(self.path):
            self.job = None
            return
        self.show_grid(self.path[self.index])
        self.index += 1
        self.job = self.root.after(STEP_MS, self.step)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()

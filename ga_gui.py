"""GUI for Feature Selection using a Genetic Algorithm + Decision Tree.

Uses the same GA operators as the notebook:
  Selection : Tournament / Roulette Wheel / Rank
  Crossover : One-Point / Two-Point
  Mutation  : Bit-Flip / Swap
  Survivors : Generational with elitism / Replacement (insert child, remove the weakest member)
  + Elitism, crossover rate, tournament size, fitness weights, StratifiedKFold CV.

Also shows the notebook's analysis: feature importance before/after GA,
important-before features selected vs not selected, feature selection
frequency over runs, and the Baseline vs GA results table.

Run:  python ga_gui.py      then the browser opens at http://127.0.0.1:5000
Needs: flask, numpy, scikit-learn
"""

import json
import random
import threading
import time
import webbrowser
from typing import Callable, List, Tuple

import numpy as np
from flask import Flask, jsonify, request
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

HOST, PORT = "127.0.0.1", 5000

# ---------------- Default config (same as the notebook) ----------------
DEFAULTS = {
    "POPULATION_SIZE": 30,
    "N_GENERATIONS": 15,
    "W_ACC": 0.9,
    "W_RED": 0.1,
    "MUTATION_RATE": 0.04,
    "CROSSOVER_RATE": 0.8,
    "ELITE_SIZE": 2,
    "TOURNAMENT_SIZE": 3,
    "N_SPLITS": 5,
    "RANDOM_STATE": 42,
    "N_EXPERIMENT_RUNS": 10,
    "TEST_SIZE": 0.2,
}

# ================================================================ Data
loaded_data = load_breast_cancer()
X, y = loaded_data.data, loaded_data.target
feature_names = [str(n) for n in loaded_data.feature_names]
target_names = [str(t) for t in loaded_data.target_names]
n_features = X.shape[1]

# These globals are (re)built from the config at the start of every run
RANDOM_STATE = DEFAULTS["RANDOM_STATE"]
fitness_cv = x_train = x_test = y_train = y_test = None


def prepare_data(n_splits, random_state, test_size):
    """Rebuild the train/test split and the CV folds, like the first cells of the notebook."""
    global RANDOM_STATE, fitness_cv, x_train, x_test, y_train, y_test
    RANDOM_STATE = random_state
    fitness_cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def evaluate_columns(columns):
    """CV accuracy on train + hold-out test accuracy + test predictions."""
    clf = DecisionTreeClassifier(random_state=RANDOM_STATE)
    cv = cross_val_score(
        clf, x_train[:, columns], y_train, cv=fitness_cv, scoring="accuracy"
    ).mean()
    clf.fit(x_train[:, columns], y_train)
    pred = clf.predict(x_test[:, columns])
    return clf, float(cv), float(accuracy_score(y_test, pred)), pred


def baseline():
    """Baseline tree on all 30 features (CV + test accuracy + feature importance)."""
    clf, cv, test, _ = evaluate_columns(np.arange(n_features))
    return cv, test, [float(v) for v in clf.feature_importances_]


prepare_data(DEFAULTS["N_SPLITS"], DEFAULTS["RANDOM_STATE"], DEFAULTS["TEST_SIZE"])
baseline_cv, baseline_test, baseline_importance = baseline()

# ================================================================ GA (from the notebook)
Individual = List[int]
Population = List[Individual]
FitnessFn = Callable[[Individual], float]


def create_individual() -> Individual:
    individual = [random.randint(0, 1) for _ in range(n_features)]
    if sum(individual) == 0:
        individual[random.randrange(n_features)] = 1
    return individual


def create_population(pop_size: int) -> Population:
    if not isinstance(pop_size, int) or pop_size < 2:
        raise ValueError("Population size must be at least 2.")
    return [create_individual() for _ in range(pop_size)]


fitness_cache = {}


def calculate_fitness(individual: Individual, W_ACC: float, W_RED: float) -> float:
    key = (tuple(individual), W_ACC, W_RED)
    if key in fitness_cache:
        return fitness_cache[key]

    selected_features = np.flatnonzero(individual)
    count_selected = len(selected_features)
    if count_selected == 0:
        fitness_cache[key] = 0.0
        return 0.0

    clf = DecisionTreeClassifier(random_state=RANDOM_STATE)
    cv_accuracy = cross_val_score(
        clf, x_train[:, selected_features], y_train, cv=fitness_cv, scoring="accuracy"
    ).mean()
    reduction_ratio = 1 - count_selected / n_features
    fitness = W_ACC * cv_accuracy + W_RED * reduction_ratio
    fitness_cache[key] = float(fitness)
    return float(fitness)


# ---------------- Selection
def tournament_selection(population, fitness_fn, num_parents, tournament_size=3):
    if not population:
        raise ValueError("Population cannot be empty.")
    if num_parents < 2:
        raise ValueError("Number of parents must be at least 2.")
    if not 1 <= tournament_size <= len(population):
        raise ValueError("Invalid tournament size.")
    parents = []
    for _ in range(num_parents):
        tournament = random.sample(population, tournament_size)
        parents.append(max(tournament, key=fitness_fn))
    return parents


def RouletteWheelSelection(population, fitnessFunction, numParents):
    if not population:
        raise ValueError("Population cannot be empty.")
    if numParents < 2:
        raise ValueError("Number of parents must be at least 2.")
    fitnessScores = [fitnessFunction(ind) for ind in population]
    totalFitness = sum(fitnessScores)
    if totalFitness <= 0:
        raise ValueError("Total fitness must be positive.")
    cumulative, s = [], 0
    for f in fitnessScores:
        s += f / totalFitness
        cumulative.append(s)
    cumulative[-1] = 1.0
    parents = []
    for _ in range(numParents):
        r = random.random()
        for i in range(len(cumulative)):
            if r <= cumulative[i]:
                parents.append(population[i])
                break
    return parents


def RankSelection(population, fitnessFunction, numParents):
    """Same as the notebook: best individual gets rank 1, weight = 1 / rank."""
    if not population:
        raise ValueError("Population cannot be empty.")
    if numParents < 2:
        raise ValueError("Number of parents must be at least 2.")
    rankedPopulation = sorted(population, key=fitnessFunction, reverse=True)
    ranks = list(range(1, len(population) + 1))
    weights = [1 / rank for rank in ranks]
    totalWeight = sum(weights)
    cumulative, s = [], 0
    for weight in weights:
        s += weight / totalWeight
        cumulative.append(s)
    cumulative[-1] = 1.0
    parents = []
    for _ in range(numParents):
        r = random.random()
        for i in range(len(cumulative)):
            if r <= cumulative[i]:
                parents.append(rankedPopulation[i])
                break
    return parents


# ---------------- Crossover
def _check_parents(parent1, parent2, crossoverRate):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have same length")
    if len(parent1) != n_features:
        raise ValueError(f"Parents must have {n_features} length")
    if not 0 <= crossoverRate <= 1:
        raise ValueError("Crossover rate must be between 0 and 1.")


def OnePointCrossover(
    parent1, parent2, crossoverRate=0.8
) -> Tuple[Individual, Individual]:
    _check_parents(parent1, parent2, crossoverRate)
    if len(parent1) < 2:
        raise ValueError("One-point crossover requires at least 2 genes.")
    if random.random() < crossoverRate:
        point = random.randint(1, len(parent1) - 1)
        return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]
    return parent1.copy(), parent2.copy()


def TwoPointCrossover(
    parent1, parent2, crossoverRate=0.8
) -> Tuple[Individual, Individual]:
    _check_parents(parent1, parent2, crossoverRate)
    if len(parent1) < 3:
        raise ValueError("Two-point crossover requires at least 3 genes.")
    if random.random() < crossoverRate:
        p1, p2 = sorted(random.sample(range(1, len(parent1)), 2))
        return (
            parent1[:p1] + parent2[p1:p2] + parent1[p2:],
            parent2[:p1] + parent1[p1:p2] + parent2[p2:],
        )
    return parent1.copy(), parent2.copy()


# ---------------- Mutation
def _check_mutation(individual, mutationRate):
    if len(individual) != n_features:
        raise ValueError(f"Individual must have {n_features} genes.")
    if not 0 <= mutationRate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1.")


def BitFlipMutation(individual, mutationRate=0.04) -> Individual:
    _check_mutation(individual, mutationRate)
    mutated = individual.copy()
    for i in range(len(mutated)):
        if random.random() < mutationRate:
            mutated[i] = 1 - mutated[i]
    if sum(mutated) == 0:
        mutated[random.randint(0, len(mutated) - 1)] = 1
    return mutated


def SwapMutation(individual, mutationRate=0.02) -> Individual:
    """Same as the notebook: each gene gets a chance to swap with an opposite gene.
    Rate 0.02 -> ~1.2 genes changed per child, same as Bit-Flip at 0.04."""
    _check_mutation(individual, mutationRate)
    mutated = individual.copy()
    if sum(mutated) == 0:
        mutated[random.randrange(n_features)] = 1
    changed = set()
    for i in range(len(mutated)):
        if i in changed:
            continue
        if random.random() < mutationRate:
            opposite = [
                j
                for j, gene in enumerate(mutated)
                if gene != mutated[i] and j not in changed
            ]
            if opposite:
                j = random.choice(opposite)
                mutated[i], mutated[j] = mutated[j], mutated[i]
                changed.update((i, j))
    return mutated


# ---------------- Elitism
def Elitism(population, fitnessFunction, eliteSize) -> Population:
    if not 0 <= eliteSize < len(population):
        raise ValueError("Elite size must be between 0 and population size - 1.")
    ranked = sorted(population, key=fitnessFunction, reverse=True)
    return [ind.copy() for ind in ranked[:eliteSize]]


SELECTION = {
    "tournament": tournament_selection,
    "roulette": RouletteWheelSelection,
    "rank": RankSelection,
}
CROSSOVER = {"one_point": OnePointCrossover, "two_point": TwoPointCrossover}
MUTATION = {"bit_flip": BitFlipMutation, "swap": SwapMutation}
SURVIVOR = ("generational", "replacement")


def run_ga(cfg, seed, on_generation, should_stop):
    """Same loop as CreateNewPopulation in the notebook, with a progress callback and Stop."""
    random.seed(seed)
    np.random.seed(seed)
    fitness_cache.clear()

    fitnessFunction = lambda ind: calculate_fitness(ind, cfg["W_ACC"], cfg["W_RED"])
    selectionFunction = SELECTION[cfg["selection"]]
    crossoverFunction = CROSSOVER[cfg["crossover"]]
    mutationFunction = MUTATION[cfg["mutation_type"]]

    population = create_population(cfg["POPULATION_SIZE"])
    populationSize = len(population)
    eliteSize = cfg["ELITE_SIZE"]

    best_history, avg_history = [], []
    for generation in range(cfg["N_GENERATIONS"]):
        if should_stop():
            break

        newPopulation = Elitism(population, fitnessFunction, eliteSize)
        numParents = populationSize - eliteSize

        if selectionFunction is tournament_selection:
            parents = selectionFunction(
                population,
                fitnessFunction,
                numParents,
                tournament_size=cfg["TOURNAMENT_SIZE"],
            )
        else:
            parents = selectionFunction(population, fitnessFunction, numParents)

        children = []
        random.shuffle(parents)
        for i in range(0, len(parents) - 1, 2):
            o1, o2 = crossoverFunction(
                parents[i], parents[i + 1], crossoverRate=cfg["CROSSOVER_RATE"]
            )
            children.append(o1)
            if len(children) < numParents:
                children.append(o2)
        while len(children) < numParents:
            children.append(random.choice(parents).copy())

        mutatedChildren = [mutationFunction(c, cfg["MUTATION_RATE"]) for c in children]

        if cfg["survivor"] == "replacement":
            # Replacement (same as the notebook): insert each child just before
            # the first member with a lower fitness, then remove the last
            # (weakest) member, so the population size stays the same.
            for child in mutatedChildren:
                childFitness = fitnessFunction(child)
                rankedPopulation = sorted(population, key=fitnessFunction, reverse=True)
                for i, member in enumerate(rankedPopulation):
                    if fitnessFunction(member) < childFitness:
                        rankedPopulation.insert(i, child)
                        rankedPopulation.pop()
                        break
                population = rankedPopulation
        else:
            # generational: elites + children replace the old population
            newPopulation.extend(mutatedChildren)
            population = newPopulation

        scores = [fitnessFunction(ind) for ind in population]
        best_history.append(max(scores))
        avg_history.append(float(np.mean(scores)))
        on_generation(generation + 1, best_history[-1], avg_history[-1])

    bestIndividual = max(population, key=fitnessFunction)
    finalFitness = fitnessFunction(bestIndividual)
    convergence = next(
        (i + 1 for i, v in enumerate(best_history) if np.isclose(v, finalFitness)), 0
    )
    return bestIndividual, finalFitness, convergence, best_history, avg_history


# ================================================================ Background job
lock = threading.Lock()
stop_event = threading.Event()
state = {
    "running": False,
    "history": [],
    "average": [],
    "result": None,
    "error": None,
    "config": None,
    "run_index": 0,
    "runs_total": 1,
    "runs": [],
    "summary": None,
    "baseline": {
        "cv": baseline_cv,
        "test": baseline_test,
        "importance": baseline_importance,
    },
    "feature_names": feature_names,
}


def worker(cfg):
    def on_generation(gen, best, average):
        with lock:
            state["history"].append(best)
            state["average"].append(average)

    try:
        prepare_data(cfg["N_SPLITS"], cfg["RANDOM_STATE"], cfg["TEST_SIZE"])
        b_cv, b_test, b_imp = baseline()
        with lock:
            state["baseline"] = {"cv": b_cv, "test": b_test, "importance": b_imp}

        def one_run(seed, index):
            with lock:
                state.update(run_index=index, history=[], average=[])
            start = time.perf_counter()
            ind, fit, conv, bh, ah = run_ga(cfg, seed, on_generation, stop_event.is_set)
            elapsed = time.perf_counter() - start
            n_sel = int(sum(ind))
            return {
                "seed": seed,
                "individual": ind,
                "fitness": fit,
                "features": n_sel,
                "reduction": (1 - n_sel / n_features) * 100,
                "cv": (
                    (fit - cfg["W_RED"] * (1 - n_sel / n_features)) / cfg["W_ACC"] * 100
                    if cfg["W_ACC"]
                    else 0.0
                ),
                "time": elapsed,
                "convergence": conv,
                "best_history": bh,
                "avg_history": ah,
            }

        # Experiment -> seeds 0 .. N_EXPERIMENT_RUNS-1 (like RunExperiment).
        # These runs are only for statistics; none of them is tested.
        runs = []
        if cfg["mode"] == "experiment":
            for k, seed in enumerate(range(cfg["N_EXPERIMENT_RUNS"])):
                if stop_event.is_set():
                    break
                runs.append(one_run(seed, k + 1))
                with lock:
                    state["runs"] = [
                        {k2: v for k2, v in r.items() if k2 != "individual"}
                        for r in runs
                    ]

        # Final run -> separate run with seed = RANDOM_STATE (like the final cell
        # in the notebook). Only this run is evaluated on the test set.
        if not stop_event.is_set():
            final_run = one_run(cfg["RANDOM_STATE"], len(runs) + 1)
        elif runs:
            # Stopped before the final run: show the best run found so far
            final_run = max(runs, key=lambda r: r["fitness"])
        else:
            raise ValueError("Stopped before any run finished.")

        best_run = final_run
        columns = np.flatnonzero(best_run["individual"])
        clf, cv, test, pred = evaluate_columns(columns)
        cm = confusion_matrix(y_test, pred).tolist()
        p, r, f, s = precision_recall_fscore_support(y_test, pred, zero_division=0)

        # ----- Feature importance AFTER GA (selected features only)
        importance_after = sorted(
            (
                {"name": feature_names[i], "value": float(v)}
                for i, v in zip(columns, clf.feature_importances_)
            ),
            key=lambda d: d["value"],
            reverse=True,
        )

        # ----- Important features before GA: selected vs not selected by GA
        selected_set = set(int(i) for i in columns)
        important_before = sorted(
            (
                {
                    "name": feature_names[i],
                    "value": b_imp[i],
                    "selected": i in selected_set,
                }
                for i in range(n_features)
                if b_imp[i] > 0
            ),
            key=lambda d: d["value"],
            reverse=True,
        )
        extra = [feature_names[i] for i in columns if b_imp[i] == 0]
        comparison = {
            "important": important_before,
            "kept": sum(d["selected"] for d in important_before),
            "dropped": sum(not d["selected"] for d in important_before),
            "extra": extra,
            "total": int(len(columns)),
        }

        # ----- Feature selection frequency over all runs (experiment mode)
        frequency = []
        if cfg["mode"] == "experiment":
            counts = np.sum([x["individual"] for x in runs], axis=0)
            frequency = sorted(
                (
                    {
                        "name": feature_names[i],
                        "count": int(counts[i]),
                        "value": float(counts[i] / len(runs) * 100),
                    }
                    for i in range(n_features)
                ),
                key=lambda d: d["value"],
                reverse=True,
            )

        # ----- Final results table (Baseline vs GA + Decision Tree)
        final_table = [
            {
                "model": "Baseline Decision Tree",
                "features": n_features,
                "reduction": 0.0,
                "cv": b_cv * 100,
                "test": b_test * 100,
            },
            {
                "model": "GA + Decision Tree",
                "features": int(len(columns)),
                "reduction": (1 - len(columns) / n_features) * 100,
                "cv": cv * 100,
                "test": test * 100,
            },
        ]

        summary = None
        if cfg["mode"] == "experiment":
            fits = np.array([x["fitness"] for x in runs])
            complete = [
                x for x in runs if len(x["best_history"]) == cfg["N_GENERATIONS"]
            ]
            summary = {
                "runs": len(runs),
                "avg_features": float(np.mean([x["features"] for x in runs])),
                "avg_reduction": float(np.mean([x["reduction"] for x in runs])),
                "avg_fitness": float(fits.mean()),
                "avg_cv": float(np.mean([x["cv"] for x in runs])),
                "avg_time": float(np.mean([x["time"] for x in runs])),
                "avg_convergence": float(np.mean([x["convergence"] for x in runs])),
                "best_fitness": float(fits.max()),
                "std_fitness": float(fits.std(ddof=1)) if len(fits) > 1 else 0.0,
                "mean_best": (
                    np.mean([x["best_history"] for x in complete], axis=0).tolist()
                    if complete
                    else []
                ),
                "mean_avg": (
                    np.mean([x["avg_history"] for x in complete], axis=0).tolist()
                    if complete
                    else []
                ),
            }

        result = {
            "fitness": best_run["fitness"],
            "cv": cv,
            "test": test,
            "seed": best_run["seed"],
            "count": int(len(columns)),
            "reduction": (1 - len(columns) / n_features) * 100,
            "features": [{"index": int(i), "name": feature_names[i]} for i in columns],
            "time": best_run["time"],
            "convergence": best_run["convergence"],
            "cm": cm,
            "classes": target_names,
            "report": [
                {
                    "cls": target_names[k],
                    "precision": float(p[k]),
                    "recall": float(r[k]),
                    "f1": float(f[k]),
                    "support": int(s[k]),
                }
                for k in range(len(target_names))
            ],
            "importance_after": importance_after,
            "comparison": comparison,
            "frequency": frequency,
            "final_table": final_table,
            "stopped": stop_event.is_set(),
        }
        with lock:
            state["result"] = result
            state["summary"] = summary
    except Exception as exc:  # shown to the user in the GUI
        with lock:
            state["error"] = str(exc)
    finally:
        with lock:
            state["running"] = False


def read_config(form):
    def number(key, label, kind, low, high):
        try:
            value = kind(str(form.get(key, "")).strip())
        except ValueError:
            raise ValueError(f"{label}: please enter a valid number.")
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        return value

    for key, options, label in (
        ("selection", SELECTION, "selection"),
        ("crossover", CROSSOVER, "crossover"),
        ("mutation_type", MUTATION, "mutation"),
    ):
        if form.get(key) not in options:
            raise ValueError(f"Unknown {label} strategy.")
    if form.get("mode") not in ("single", "experiment"):
        raise ValueError("Unknown run mode.")
    if form.get("survivor") not in SURVIVOR:
        raise ValueError("Unknown survivor selection.")

    cfg = {
        "mode": form["mode"],
        "selection": form["selection"],
        "crossover": form["crossover"],
        "mutation_type": form["mutation_type"],
        "survivor": form["survivor"],
        "POPULATION_SIZE": number("POPULATION_SIZE", "POPULATION_SIZE", int, 4, 300),
        "N_GENERATIONS": number("N_GENERATIONS", "N_GENERATIONS", int, 1, 300),
        "W_ACC": number("W_ACC", "W_ACC", float, 0, 1),
        "W_RED": number("W_RED", "W_RED", float, 0, 1),
        "MUTATION_RATE": number("MUTATION_RATE", "MUTATION_RATE", float, 0, 1),
        "CROSSOVER_RATE": number("CROSSOVER_RATE", "CROSSOVER_RATE", float, 0, 1),
        "ELITE_SIZE": number("ELITE_SIZE", "ELITE_SIZE", int, 0, 299),
        "TOURNAMENT_SIZE": number("TOURNAMENT_SIZE", "TOURNAMENT_SIZE", int, 1, 300),
        "N_SPLITS": number("N_SPLITS", "N_SPLITS", int, 2, 20),
        "RANDOM_STATE": number("RANDOM_STATE", "RANDOM_STATE", int, 0, 999999),
        "N_EXPERIMENT_RUNS": number(
            "N_EXPERIMENT_RUNS", "N_EXPERIMENT_RUNS", int, 1, 100
        ),
        "TEST_SIZE": number("TEST_SIZE", "TEST_SIZE", float, 0.05, 0.5),
    }
    if cfg["survivor"] == "replacement":
        cfg["ELITE_SIZE"] = (
            0  # replacement never removes a better member, so no elites needed
        )
    if cfg["W_ACC"] + cfg["W_RED"] == 0:
        raise ValueError("W_ACC and W_RED cannot both be 0.")
    if cfg["ELITE_SIZE"] >= cfg["POPULATION_SIZE"]:
        raise ValueError("ELITE_SIZE must be smaller than POPULATION_SIZE.")
    if cfg["POPULATION_SIZE"] - cfg["ELITE_SIZE"] < 2:
        raise ValueError(
            "POPULATION_SIZE - ELITE_SIZE must be at least 2 (at least 2 parents are needed)."
        )
    if (
        cfg["selection"] == "tournament"
        and cfg["TOURNAMENT_SIZE"] > cfg["POPULATION_SIZE"]
    ):
        raise ValueError("TOURNAMENT_SIZE cannot be larger than POPULATION_SIZE.")
    return cfg


# ================================================================ Web interface
app = Flask(__name__)

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GA Feature Selection</title>
<style>
 *{box-sizing:border-box} body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:#f3f5f9;color:#1d2433}
 header{background:#1f3a5f;color:#fff;padding:16px 24px} header h1{margin:0;font-size:20px} header p{margin:4px 0 0;opacity:.85;font-size:13px}
 main{display:grid;grid-template-columns:320px 1fr;gap:16px;padding:16px;max-width:1360px;margin:auto;align-items:start}
 .box{background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 4px #0001}
 form.box{position:sticky;top:12px;max-height:calc(100vh - 24px);overflow:auto}
 h2{font-size:15px;margin:0 0 4px} h3{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#1f3a5f;margin:16px 0 2px;padding-top:10px;border-top:1px solid #e6e9f0}
 label{display:block;font-size:12.5px;font-weight:600;margin:8px 0 3px}
 label code{display:block;font-weight:400;font-size:10.5px;color:#667085;font-family:Consolas,monospace}
 select,input{width:100%;padding:7px 8px;border:1px solid #c8cfdb;border-radius:6px;font-size:14px}
 input:disabled{background:#f3f5f9;color:#98a2b3}
 .row{display:grid;grid-template-columns:1fr 1fr;gap:8px} .hint{font-size:12px;color:#667085;margin:4px 0 0}
 button{width:100%;padding:11px;margin-top:14px;border:0;border-radius:6px;font-size:15px;font-weight:600;cursor:pointer;color:#fff;background:#2563eb}
 button.stop{background:#c0392b;margin-top:8px}
 button.reset{background:#fff;color:#1f3a5f;border:1px solid #c8cfdb;margin-top:8px;font-size:13px;padding:8px}
 button:disabled{opacity:.45;cursor:default}
 .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}
 .card b{display:block;font-size:22px;margin:6px 0 2px} .card span,.card small{font-size:12px;color:#667085}
 progress{width:100%;height:10px;margin-top:12px} #status{font-size:13px;margin:8px 0 0} .error{color:#c0392b;font-weight:600}
 svg{width:100%;height:auto} table{width:100%;border-collapse:collapse;font-size:13px} td,th{text-align:left;padding:6px 8px;border-bottom:1px solid #e6e9f0}
 section{display:flex;flex-direction:column;gap:16px;min-width:0}
 .two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
 .cm td{text-align:center;font-weight:600;font-size:15px;padding:12px} .cm th{text-align:center}
 .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;margin-bottom:12px}
 .stats div{background:#f3f5f9;border-radius:6px;padding:8px 10px;font-size:12px;color:#667085} .stats b{display:block;color:#1d2433;font-size:16px}
 tr.best td{background:#eaf1ff;font-weight:600}
 @media(max-width:900px){main,.two{grid-template-columns:1fr} form.box{position:static;max-height:none}}
</style></head><body>
<header><h1>Feature Selection: Genetic Algorithm + Decision Tree</h1>
<p>Breast Cancer Wisconsin dataset &middot; 569 samples &middot; 30 features</p></header>
<main>
<form class="box" id="form" novalidate>
 <h2>Configuration</h2>
 <p class="hint">Defaults are the notebook values.</p>

 <h3>Run Mode</h3>
 <label for="mode">Mode</label>
 <select id="mode"><option value="single">Single run (seed = RANDOM_STATE)</option><option value="experiment">Experiment (seeds 0 .. N-1) + final run</option></select>
 <label for="N_EXPERIMENT_RUNS">Experiment Runs<code>N_EXPERIMENT_RUNS</code></label><input id="N_EXPERIMENT_RUNS" type="number" min="1" max="100">

 <h3>Operators</h3>
 <label for="selection">Selection</label>
 <select id="selection"><option value="tournament">Tournament</option><option value="roulette">Roulette Wheel</option><option value="rank">Rank</option></select>
 <label for="crossover">Crossover</label>
 <select id="crossover"><option value="one_point">One-Point</option><option value="two_point">Two-Point</option></select>
 <label for="mutation_type">Mutation</label>
 <select id="mutation_type"><option value="bit_flip">Bit-Flip</option><option value="swap">Swap</option></select>
 <label for="survivor">Survivor Selection</label>
 <select id="survivor"><option value="generational">Generational + Elitism</option><option value="replacement">Replacement (replace worst)</option></select>

 <h3>GA Parameters</h3>
 <div class="row">
  <div><label for="POPULATION_SIZE">Population<code>POPULATION_SIZE</code></label><input id="POPULATION_SIZE" type="number" min="4" max="300"></div>
  <div><label for="N_GENERATIONS">Generations<code>N_GENERATIONS</code></label><input id="N_GENERATIONS" type="number" min="1" max="300"></div>
  <div><label for="MUTATION_RATE">Mutation Rate<code>MUTATION_RATE</code></label><input id="MUTATION_RATE" type="number" min="0" max="1" step="0.01"></div>
  <div><label for="CROSSOVER_RATE">Crossover Rate<code>CROSSOVER_RATE</code></label><input id="CROSSOVER_RATE" type="number" min="0" max="1" step="0.05"></div>
  <div><label for="ELITE_SIZE">Elite Size<code>ELITE_SIZE</code></label><input id="ELITE_SIZE" type="number" min="0" max="299"></div>
  <div><label for="TOURNAMENT_SIZE">Tournament Size<code>TOURNAMENT_SIZE</code></label><input id="TOURNAMENT_SIZE" type="number" min="1" max="300"></div>
 </div>

 <h3>Fitness Weights</h3>
 <div class="row">
  <div><label for="W_ACC">Accuracy<code>W_ACC</code></label><input id="W_ACC" type="number" min="0" max="1" step="0.05"></div>
  <div><label for="W_RED">Reduction<code>W_RED</code></label><input id="W_RED" type="number" min="0" max="1" step="0.05"></div>
 </div>

 <h3>Evaluation</h3>
 <div class="row">
  <div><label for="N_SPLITS">CV Folds<code>N_SPLITS</code></label><input id="N_SPLITS" type="number" min="2" max="20"></div>
  <div><label for="RANDOM_STATE">Random State<code>RANDOM_STATE</code></label><input id="RANDOM_STATE" type="number" min="0" max="999999"></div>
  <div><label for="TEST_SIZE">Test Size<code>test_size</code></label><input id="TEST_SIZE" type="number" min="0.05" max="0.5" step="0.05"></div>
 </div>

 <button id="run" type="submit">Run Genetic Algorithm</button>
 <button id="stop" class="stop" type="button" disabled>Stop</button>
 <button id="reset" class="reset" type="button">Reset to defaults</button>
 <progress id="bar" value="0" max="1"></progress>
 <p id="status">Ready.</p>
</form>
<section>
 <div class="cards">
  <div class="box card"><span>Selected Features</span><b id="count">-</b><small>out of 30</small></div>
  <div class="box card"><span>Feature Reduction</span><b id="reduction">-</b><small>features removed</small></div>
  <div class="box card"><span>CV Accuracy</span><b id="cv">-</b><small id="bcv">Baseline: -</small></div>
  <div class="box card"><span>Test Accuracy</span><b id="test">-</b><small id="btest">Baseline: -</small></div>
  <div class="box card"><span>Best Fitness</span><b id="fitness">-</b><small id="wsmall">W_ACC acc + W_RED reduction</small></div>
  <div class="box card"><span>Convergence</span><b id="conv">-</b><small id="time">execution time</small></div>
 </div>
 <div class="box"><h2 id="charttitle">Fitness Evolution over Generations</h2><svg id="chart" viewBox="0 0 800 330" role="img" aria-label="Fitness per generation"></svg></div>
 <div class="box" id="expbox" style="display:none"><h2>Experiment Summary</h2><div id="exp"></div></div>
 <div class="two">
  <div class="box"><h2>Confusion Matrix (Test Set)</h2><div id="cm"><p class="hint">Run the algorithm to see results.</p></div></div>
  <div class="box"><h2>Classification Report</h2><div id="report"><p class="hint">Run the algorithm to see results.</p></div></div>
 </div>
 <div class="box"><h2>Selected Feature Names</h2><table><thead><tr><th>#</th><th>Index</th><th>Feature</th></tr></thead>
  <tbody id="features"><tr><td colspan="3">Run the algorithm to see results.</td></tr></tbody></table></div>
 <div class="box"><h2>Final Results: Baseline vs GA + Decision Tree</h2><div id="final"><p class="hint">Run the algorithm to see results.</p></div>
  <p class="hint">The GA CV accuracy was used during feature selection, so it is not an independent estimate. The test accuracy is the independent one.</p></div>
 <div class="two">
  <div class="box"><h2>Feature Importance - Before GA (Baseline, 30 features)</h2><div id="impBefore"></div></div>
  <div class="box"><h2>Feature Importance - After GA</h2><div id="impAfter"><p class="hint">Run the algorithm to see results.</p></div></div>
 </div>
 <div class="box"><h2>Important Features Before GA: selected vs not selected by GA</h2>
  <p class="hint"><span style="color:#16794c;font-weight:600">Green</span> = selected by GA, <span style="color:#c0392b;font-weight:600">red</span> = not selected. "Important" = baseline importance &gt; 0.</p>
  <div id="impCompare"><p class="hint">Run the algorithm to see results.</p></div></div>
 <div class="box" id="freqbox" style="display:none"><h2>Feature Selection Frequency over Runs (top 15)</h2><div id="freq"></div></div>
</section>
</main>
<script>
const DEFAULTS = __DEFAULTS__;
const $ = id => document.getElementById(id);
let timer = null;
const NUMS = Object.keys(DEFAULTS);
const FIELDS = ["mode","selection","crossover","mutation_type","survivor"].concat(NUMS);
function message(text, isError){ $("status").textContent = text; $("status").className = isError ? "error" : ""; }
function syncEnabled(){
  $("TOURNAMENT_SIZE").disabled = $("selection").value !== "tournament";
  $("N_EXPERIMENT_RUNS").disabled = $("mode").value !== "experiment";
  // Replacement never removes a better member, so Elite Size is not used
  $("ELITE_SIZE").disabled = $("survivor").value === "replacement";
}
function resetDefaults(){
  NUMS.forEach(k => $(k).value = DEFAULTS[k]);
  $("mode").value = "single"; $("selection").value = "tournament"; $("crossover").value = "one_point"; $("mutation_type").value = "bit_flip"; $("survivor").value = "generational";
  syncEnabled();
}
// Swap changes 2 genes per swap, so it uses half the Bit-Flip rate (fair comparison, like the notebook)
$("mutation_type").addEventListener("change", () => $("MUTATION_RATE").value = $("mutation_type").value === "swap" ? DEFAULTS.MUTATION_RATE / 2 : DEFAULTS.MUTATION_RATE);
$("selection").addEventListener("change", syncEnabled);
$("mode").addEventListener("change", syncEnabled);
$("survivor").addEventListener("change", syncEnabled);
$("reset").addEventListener("click", resetDefaults);

function draw(best, avg){
  const svg = $("chart"), L=60, R=780, T=34, B=280;
  if(!best.length){ svg.innerHTML = '<text x="400" y="165" text-anchor="middle" fill="#667085">No data yet</text>'; return; }
  const all = best.concat(avg); let lo = Math.min(...all), hi = Math.max(...all);
  const pad = Math.max((hi-lo)*0.08, 0.002); lo -= pad; hi += pad;
  const n = best.length-1, X = i => L + (n ? i/n : 0)*(R-L), Y = v => B - (v-lo)/(hi-lo)*(B-T);
  let s = "";
  for(let k=0;k<=5;k++){ const v = lo+(hi-lo)*k/5;
    s += `<line x1="${L}" x2="${R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e6e9f0"/><text x="${L-8}" y="${Y(v)+4}" font-size="11" text-anchor="end" fill="#667085">${v.toFixed(3)}</text>`; }
  const step = Math.max(1, Math.ceil(n/15));
  for(let i=0;i<=n;i+=step) s += `<text x="${X(i)}" y="${B+18}" font-size="11" text-anchor="middle" fill="#667085">${i+1}</text>`;
  const line = (arr,c) => `<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${arr.map((v,i)=>X(i)+","+Y(v)).join(" ")}"/>` +
    arr.map((v,i)=>`<circle cx="${X(i)}" cy="${Y(v)}" r="${n>60?1.5:3.5}" fill="${c}"><title>Generation ${i+1}: ${v.toFixed(5)}</title></circle>`).join("");
  s += line(avg,"#e08a1e") + line(best,"#2563eb");
  s += `<text x="420" y="${B+40}" font-size="12" text-anchor="middle">Generation</text>`;
  s += `<circle cx="${L+8}" cy="14" r="5" fill="#2563eb"/><text x="${L+20}" y="18" font-size="12">Best fitness</text>`;
  s += `<circle cx="${L+128}" cy="14" r="5" fill="#e08a1e"/><text x="${L+140}" y="18" font-size="12">Average fitness</text>`;
  svg.innerHTML = s;
}
function hbar(id, items, opts = {}){
  if(!items.length){ $(id).innerHTML = '<p class="hint">No data.</p>'; return; }
  const rowH = 20, L = 200, W = 640, T = 6, H = T + items.length*rowH + 6;
  const max = opts.max || Math.max(...items.map(d => d.value)) || 1;
  const fmt = opts.fmt || (v => v.toFixed(4)), color = opts.color || (() => "#2563eb");
  let s = "";
  items.forEach((d, i) => {
    const y = T + i*rowH, w = (W - L - 60) * d.value / max;
    s += `<text x="${L-6}" y="${y+14}" font-size="11.5" text-anchor="end" fill="#1d2433">${d.name}</text>` +
         `<rect x="${L}" y="${y+3}" width="${Math.max(w, 1)}" height="${rowH-6}" rx="2" fill="${color(d)}"><title>${d.name}: ${fmt(d.value)}</title></rect>` +
         `<text x="${L+w+5}" y="${y+14}" font-size="11" fill="#667085">${fmt(d.value)}</text>`;
  });
  $(id).innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}</svg>`;
}
function showBaselineImportance(b, names){
  if(!b.importance) return;
  const items = names.map((n, i) => ({name: n, value: b.importance[i]})).sort((a, c) => c.value - a.value);
  hbar("impBefore", items);
}
function showFinalTable(rows){
  $("final").innerHTML = `<table><tr><th>Model</th><th>Number of Features</th><th>Feature Reduction (%)</th><th>CV Accuracy (%)</th><th>Independent Test Accuracy (%)</th></tr>` +
    rows.map(r => `<tr><td>${r.model}</td><td>${r.features}</td><td>${r.reduction.toFixed(2)}</td><td>${r.cv.toFixed(2)}</td><td>${r.test.toFixed(2)}</td></tr>`).join("") + `</table>`;
}
function showComparison(c){
  hbar("impCompare", c.important, {color: d => d.selected ? "#16794c" : "#c0392b"});
  const st = (l, v) => `<div>${l}<b>${v}</b></div>`;
  $("impCompare").innerHTML += `<div class="stats" style="margin-top:12px">` +
    st("Important before & selected by GA", c.kept) + st("Important before & NOT selected", c.dropped) +
    st("Selected by GA but NOT important", c.extra.length) + st("Total selected by GA", c.total) + `</div>` +
    (c.extra.length ? `<p class="hint">Selected by GA but not important before: ${c.extra.join(", ")}</p>` : "");
}
function clearResults(){
  ["count","reduction","cv","test","fitness","conv"].forEach(i => $(i).textContent = "-");
  $("time").textContent = "execution time";
  $("features").innerHTML = '<tr><td colspan="3">Waiting for results...</td></tr>';
  $("cm").innerHTML = $("report").innerHTML = $("final").innerHTML = $("impAfter").innerHTML = $("impCompare").innerHTML = '<p class="hint">Waiting for results...</p>';
  $("expbox").style.display = "none"; $("freqbox").style.display = "none";
}
function busy(on){ $("run").disabled = on; $("stop").disabled = !on; }
function showCM(cm, cls){
  const max = Math.max(...cm.flat());
  const cell = (v, diag) => { const a = 0.12 + 0.75*v/max; const c = diag ? `rgba(37,99,235,${a})` : `rgba(192,57,43,${v?a:0.05})`;
    return `<td style="background:${c};color:${a>0.5?'#fff':'#1d2433'}">${v}</td>`; };
  $("cm").innerHTML = `<table class="cm"><tr><th></th><th>Pred: ${cls[0]}</th><th>Pred: ${cls[1]}</th></tr>` +
    cm.map((row,i)=>`<tr><th>True: ${cls[i]}</th>${row.map((v,j)=>cell(v,i===j)).join("")}</tr>`).join("") + `</table>`;
}
function showReport(rep){
  $("report").innerHTML = `<table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>` +
    rep.map(r=>`<tr><td>${r.cls}</td><td>${r.precision.toFixed(3)}</td><td>${r.recall.toFixed(3)}</td><td>${r.f1.toFixed(3)}</td><td>${r.support}</td></tr>`).join("") + `</table>`;
}
function showExperiment(sm, runs, c){
  const st = (l,v) => `<div>${l}<b>${v}</b></div>`;
  $("exp").innerHTML = `<div class="stats">` +
    st("Average Features", sm.avg_features.toFixed(2)) + st("Average Reduction", sm.avg_reduction.toFixed(2)+"%") +
    st("Average Fitness", sm.avg_fitness.toFixed(4)) + st("Average CV Accuracy", sm.avg_cv.toFixed(2)+"%") +
    st("Average Time", sm.avg_time.toFixed(3)+" s") + st("Average Convergence Gen", sm.avg_convergence.toFixed(2)) +
    st("Best Fitness", sm.best_fitness.toFixed(4)) + st("Std Fitness", sm.std_fitness.toFixed(4)) + `</div>` +
    `<table><tr><th>Run</th><th>Features</th><th>Reduction (%)</th><th>Fitness</th><th>CV Accuracy (%)</th><th>Time (s)</th><th>Convergence Gen</th></tr>` +
    runs.map(r=>`<tr><td>${r.seed+1}</td><td>${r.features}</td><td>${r.reduction.toFixed(2)}</td><td>${r.fitness.toFixed(4)}</td><td>${r.cv.toFixed(2)}</td><td>${r.time.toFixed(3)}</td><td>${r.convergence}</td></tr>`).join("") +
    `</table><p class="hint">These ${sm.runs} runs are for statistics only (like RunExperiment). The cards, confusion matrix and tables below come from a separate final run with seed = RANDOM_STATE (${c.RANDOM_STATE}), like the final cell in the notebook.</p>`;
  $("expbox").style.display = "";
}
async function poll(){
  let s;
  try { s = await (await fetch("/status")).json(); }
  catch(e){ message("Cannot reach the program. Is ga_gui.py still running?", true); busy(false); return; }
  $("bcv").textContent = `Baseline: ${(s.baseline.cv*100).toFixed(2)}%`;
  $("btest").textContent = `Baseline: ${(s.baseline.test*100).toFixed(2)}%`;
  showBaselineImportance(s.baseline, s.feature_names);
  const c = s.config, gens = c ? c.N_GENERATIONS : 1, runsTotal = c && c.mode === "experiment" ? c.N_EXPERIMENT_RUNS + 1 : 1;
  const done = s.history.length;
  if(s.running){
    draw(s.history, s.average);
    const isFinal = runsTotal > 1 && s.run_index === runsTotal;
    $("charttitle").textContent = runsTotal === 1 ? "Genetic Algorithm Evolution" : isFinal ? `Final run (seed ${c.RANDOM_STATE})` : `Experiment run ${s.run_index} of ${runsTotal-1}`;
    $("bar").max = gens*runsTotal; $("bar").value = (s.run_index-1)*gens + done;
    busy(true);
    message(runsTotal === 1 ? `Running... generation ${done} of ${gens}` : isFinal ? `Running final run (seed ${c.RANDOM_STATE})... generation ${done}/${gens}` : `Running... experiment run ${s.run_index}/${runsTotal-1}, generation ${done}/${gens}`);
    timer = setTimeout(poll, 300); return;
  }
  busy(false);
  if(s.error){ message(s.error, true); return; }
  const r = s.result; if(!r){ draw([], []); return; }
  $("bar").max = 1; $("bar").value = 1;
  const sm = s.summary;
  if(sm && sm.mean_best.length){
    draw(sm.mean_best, sm.mean_avg);
    $("charttitle").textContent = `Genetic Algorithm Evolution over ${sm.runs} runs`;
  } else {
    draw(s.history, s.average);
    $("charttitle").textContent = "Genetic Algorithm Evolution";
  }
  $("count").textContent = r.count; $("reduction").textContent = r.reduction.toFixed(2)+"%";
  $("cv").textContent = (r.cv*100).toFixed(2)+"%"; $("test").textContent = (r.test*100).toFixed(2)+"%";
  $("fitness").textContent = r.fitness.toFixed(5);
  $("wsmall").textContent = `${c.W_ACC} acc + ${c.W_RED} reduction`;
  $("conv").textContent = "Gen " + r.convergence; $("time").textContent = r.time.toFixed(2) + " s execution time";
  $("features").innerHTML = r.features.map((f,i)=>`<tr><td>${i+1}</td><td>${f.index}</td><td>${f.name}</td></tr>`).join("");
  showCM(r.cm, r.classes); showReport(r.report);
  showFinalTable(r.final_table);
  hbar("impAfter", r.importance_after);
  showComparison(r.comparison);
  if(sm) showExperiment(sm, s.runs, c);
  if(r.frequency && r.frequency.length){
    hbar("freq", r.frequency.slice(0, 15), {max: 100, fmt: v => v.toFixed(0) + "%"});
    $("freqbox").style.display = "";
  }
  message(r.stopped ? "Stopped. Showing the best solution found so far." : "Finished successfully.");
}
$("form").addEventListener("submit", async e => {
  e.preventDefault(); clearTimeout(timer);
  const body = {}; FIELDS.forEach(i => body[i] = $(i).value);
  busy(true);
  try {
    const res = await fetch("/run", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const out = await res.json();
    if(!res.ok){ message(out.error, true); busy(false); return; }
    clearResults(); poll();
  } catch(err){ message("Cannot reach the program. Is ga_gui.py still running?", true); busy(false); }
});
$("stop").addEventListener("click", () => fetch("/stop", {method:"POST"}));
resetDefaults(); draw([], []); poll();
</script></body></html>"""


@app.get("/")
def index():
    return PAGE.replace("__DEFAULTS__", json.dumps(DEFAULTS))


@app.post("/run")
def start():
    try:
        cfg = read_config(request.get_json(silent=True) or {})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    with lock:
        if state["running"]:
            return jsonify(error="The algorithm is already running."), 409
        state.update(
            running=True,
            history=[],
            average=[],
            result=None,
            error=None,
            config=cfg,
            run_index=0,
            runs=[],
            summary=None,
        )
        stop_event.clear()
    threading.Thread(target=worker, args=(cfg,), daemon=True).start()
    return jsonify(ok=True)


@app.post("/stop")
def stop():
    stop_event.set()
    return jsonify(ok=True)


@app.get("/status")
def status():
    with lock:
        return jsonify(state)


if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    print(f"Open {url} in your browser. Press Ctrl+C here to close the program.")
    threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    app.run(host=HOST, port=PORT, debug=False)

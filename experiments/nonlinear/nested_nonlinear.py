import pickle

import numpy as np

from stlpy.benchmarks import NestedNonlinear
from stlpy.solvers import DrakeSmoothSolver, DrakeSmoothSolverExact

T = 50

# Define the system and specification
scenario = NestedNonlinear(T)
spec = scenario.GetSpecification()
sys = scenario.GetSystem()

# Specify any additional running cost (this helps the numerics in
# a gradient-based method)
Q = np.diag([0, 0, 0])
R = np.diag([0.1, 1])

# Robustness cost weight
alpha = 10.0

# Initial state
x0 = np.array([2, 3, -np.pi / 2])

n_exp = 10  # Monte Carlo experiments
data = {}
solvers = {"DrakeSmoothSolver": DrakeSmoothSolver, "DrakeSmoothSolverExact": DrakeSmoothSolverExact}

for solver_name, solver_class in solvers.items():
    print("Running solver:", solver_name)
    if solver_name == "DrakeSmoothSolver":
        solver = solver_class(spec, sys, x0, T, robustness_cost_weight=alpha, k=25, verbose=False)
    else:
        solver = solver_class(spec, sys, x0, T, robustness_cost_weight=alpha, verbose=False)
    u_min = np.array([-1, -1])
    u_max = np.array([1, 1])
    x_min = np.array([-10.0, -10.0, -2 * np.pi])
    x_max = np.array([10.0, 10.0, 2 * np.pi])
    solver.AddControlBounds(u_min, u_max)
    solver.AddStateBounds(x_min, x_max)
    solver.AddQuadraticCost(Q, R)
    data[solver_name] = {}
    best_optimal_value = np.inf
    best_seed = None
    for i in range(n_exp):
        try:
            x, u, y, rho, optimal_cost, solve_time = solver.Solve(seed=i)
        except Exception as e:
            print("  Seed {i}: Solver failed with exception {e}".format(i=i, e=e))
            continue
        if optimal_cost < best_optimal_value:
            best_optimal_value = optimal_cost
            best_seed = i
        data[solver_name][i] = {"x": x, "u": u, "y": y, "rho": rho, "solve_time": solve_time}
    data[solver_name]["best_seed"] = best_seed
    data[solver_name]["best_optimal_value"] = best_optimal_value
    if best_seed is None:
        print("No successful runs for {solver_name},  skipping plot.".format(solver_name=solver_name))
        continue

    print(
        "Solver: {solver_name}, Best seed: {best_seed}, "
        "Optimal cost: {best_cost:.4f}, rho: {rho:.4f}, "
        "Solve time: {solve_time:.4f} sec".format(
            solver_name=solver_name,
            best_seed=best_seed,
            best_cost=best_optimal_value,
            rho=data[solver_name][best_seed]["rho"],
            solve_time=data[solver_name][best_seed]["solve_time"],
        )
    )


file_name = "experiments/nonlinear/nested_nonlinear_data_{}.pkl".format(n_exp)
with open(file_name, "wb") as f:
    pickle.dump(data, f)

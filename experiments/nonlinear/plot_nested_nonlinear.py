import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from stlpy.benchmarks import NestedNonlinear

plt.style.use('science')
matplotlib.use('TkAgg')

num_exps = 10
data = pickle.load(open("experiments/nonlinear/nested_nonlinear_data_{}.pkl".format(num_exps), "rb"))

best_baseline_idx = data["DrakeSmoothSolver"]["best_seed"]
best_baseline_sol = data["DrakeSmoothSolver"][best_baseline_idx]['x']
best_ours_idx = data["DrakeSmoothSolverExact"]["best_seed"]
best_ours_sol = data["DrakeSmoothSolverExact"][best_ours_idx]['x']

T = 50
scenario = NestedNonlinear(T)
spec = scenario.GetSpecification()

fig, axs = plt.subplots(1, 2, figsize=(8, 6), constrained_layout=True)

for ax, (solver_name, best_sol) in zip(
    axs.flatten(), [("Baseline Smooth", best_baseline_sol), ("Our Smooth", best_ours_sol)]
):
    ax.add_patch(matplotlib.patches.Circle((2, 3), 0.15, color='black', alpha=0.3, fill=False))

    scenario.add_to_plot(ax)
    t_idx = np.arange(best_sol.shape[1])
    ax.tick_params(axis='both', which='major', labelsize=12, length=6, width=1.2)
    sc = ax.scatter(best_sol[0, :], best_sol[1, :], c=t_idx, cmap='plasma_r', s=30)


cb = fig.colorbar(sc, ax=axs, location='right', use_gridspec=True, label='Time Step')
cb.ax.tick_params(labelsize=12, length=6, width=1.2)
cb.set_label('Time Step', fontsize=13)

plt.savefig("experiments/nonlinear/nested_nonlinear_best_trajectory_comparison.svg", format='svg')

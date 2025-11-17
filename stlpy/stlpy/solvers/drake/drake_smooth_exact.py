import numpy as np
from pydrake.all import eq, le

from ...STL import LinearPredicate, NonlinearPredicate
from .drake_smooth import DrakeSmoothSolver


class DrakeSmoothSolverExact(DrakeSmoothSolver):
    def __init__(self, spec, sys, x0, T, robustness_cost_weight, verbose=True):
        super().__init__(spec, sys, x0, T, robustness_cost_weight, None, verbose)
        if self.verbose:
            print("Using the exact version of the smooth robustness measure.")

    def AddSubformulaConstraints(self, formula, rho, t):
        if isinstance(formula, LinearPredicate):
            # rho = a'y - b
            y = self.y[:, t]
            self.mp.AddConstraint(eq(formula.a.T @ y - formula.b, rho))

        elif isinstance(formula, NonlinearPredicate):
            # rho = g(y)
            y = self.y[:, t]
            self.mp.AddConstraint(eq(formula.g(y), rho))

        # We haven't reached the bottom of the tree, so keep adding
        # boolean constraints recursively
        else:
            rho_subs = []
            for i, subformula in enumerate(formula.subformula_list):
                rho_sub = self.mp.NewContinuousVariables(1, str(self.num_rho_vars))
                self.num_rho_vars += 1
                subformula.rho_var = rho_sub
                t_sub = formula.timesteps[i]  # the timestep at which this formula
                # should hold
                self.AddSubformulaConstraints(subformula, rho_sub, t + t_sub)
                rho_subs.append(rho_sub)

            if formula.combination_type == "and":
                # rho = min(rho_subs)
                self._add_min_constraint(rho, rho_subs)

            elif formula.combination_type == "or":
                # rho = max(rho_subs)
                self._add_max_constraint(rho, rho_subs, formula)

    def _add_max_constraint(self, rho, sub_rhos, formula):
        n = len(sub_rhos)
        mu = self.mp.NewContinuousVariables(n) 
        self.num_mu_vars += n
        formula.mu_vars = mu

        # sum(mu) == 1
        self.mp.AddLinearEqualityConstraint(np.ones(n), 1.0, mu)

        # mu >= 0
        self.mp.AddBoundingBoxConstraint(np.zeros(n), np.full(n, np.inf), mu)

        # convex combination lower-bounds rho by a weighted sum of sub_rhos
        combo = sum(mu[i] * sub_rhos[i] for i in range(n))
        self.mp.AddConstraint(le(rho, combo))

    def _add_min_constraint(self, rho, sub_rhos):
        for sub_rho in sub_rhos:
            self.mp.AddLinearConstraint(le(rho, sub_rho))

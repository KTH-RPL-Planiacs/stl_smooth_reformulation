import time

import numpy as np
from pydrake.all import CommonSolverOption, IpoptSolver, SnoptSolver, SolverOptions, eq, le

from ...STL import LinearPredicate, NonlinearPredicate
from .drake_base import DrakeSTLSolver


class DrakeSmoothSolver(DrakeSTLSolver):
    """
    Given an :class:`.STLFormula` :math:`\\varphi` and a :class:`.LinearSystem`,
    solve the optimization problem

    .. math::

        \max ~& \\rho^{\\varphi}(y_0,y_1,\dots,y_T)

        \\text{s.t. } & x_0 \\text{ fixed}

        & x_{t+1} = f(x_t, u_t)

        & y_{t} = g(x_t, u_t)

    where :math:`\\rho^{\\varphi}` is defined using a smooth approximation
    of min and max. We then use one of the general nonlinear solvers availible
    in Drake to find a locally optimal solution.

    .. Note::

        This class implements the algorithm described in

        Gilpin, Y, et al. *A Smooth Robustness Measure of Signal Temporal Logic for Symbolic Control*.
        IEEE Control Systems Letters, 2021. https://arxiv.org/abs/2006.05239.

    .. Note::

        This method is most effective when used in conjunction with the SNOPT
        sparse SQP solver. SNOPT is included with the binary version of Drake, but
        requires a license when built from source.

    :param spec:    An :class:`.STLFormula` describing the specification.
    :param sys:     A :class:`.LinearSystem` describing the system dynamics.
    :param x0:      A ``(n,1)`` numpy matrix describing the initial state.
    :param T:       A positive integer fixing the total number of timesteps :math:`T`.
    :param k:       (optional). A smoothing parameter characterizing the tightness of
                    the smooth approximation. Larger values give a tighter approximation.
    :param verbose: (optional) A boolean indicating whether to print detailed
                    solver info. Default is ``True``.
    """

    def __init__(self, spec, sys, x0, T, robustness_cost_weight, k=2.0, verbose=True):
        DrakeSTLSolver.__init__(self, spec, sys, x0, T, verbose)
        self.k = k

        if self.verbose:
            print("Setting up optimization problem...")
            st = time.time()  # for computing setup time

        # Choose a solver
        snopt_solver = SnoptSolver()
        if snopt_solver.available():
            self.solver = snopt_solver
            self.solver_type = "snopt"
        else:
            print("\nWarning: this Drake installation does not include the sparse SQP solver SNOPT.")
            print("We'll try to use IPOPT instead, but this is slower and less reliable.")
            print(
                "See https://drake.mit.edu/doxygen_cxx/classdrake_1_1solvers_1_1_snopt_solver.html for more details.\n"
            )
            self.solver = IpoptSolver()
            self.solver_type = "ipopt"
        self.num_rho_vars = 0
        self.num_mu_vars = 0
        # Add cost and constraints to the optimization problem
        self.AddDynamicsConstraints()
        self.AddSTLConstraints()
        self.AddRobustnessCost(robustness_cost_weight)
        self.AddRobustnessConstraint()

        if self.verbose:
            print(f"Setup complete in {time.time()-st} seconds.")

    def AddDynamicsConstraints(self):
        # Initial condition
        self.mp.AddConstraint(eq(self.x[:, 0], self.x0))

        # Dynamics
        for t in range(self.T - 1):
            self.mp.AddConstraint(eq(self.x[:, t + 1], self.sys.f(self.x[:, t], self.u[:, t])))
            self.mp.AddConstraint(eq(self.y[:, t], self.sys.g(self.x[:, t], self.u[:, t])))
        self.mp.AddConstraint(eq(self.y[:, self.T - 1], self.sys.g(self.x[:, self.T - 1], self.u[:, self.T - 1])))

    def Solve(self, seed, initial_guess=None):
        if initial_guess is None:
            rng = np.random.default_rng(seed)
            initial_guess = rng.normal(size=self.mp.num_vars())
            self.mp.SetInitialGuess(self.mp.decision_variables(), initial_guess)
        else:
            rng = np.random.default_rng(seed)
            initial_guess_y = initial_guess['y']
            initial_guess_x = initial_guess['x']
            initial_guess_u = initial_guess['u']
            self.mp.SetInitialGuess(self.y, initial_guess_y)
            self.mp.SetInitialGuess(self.x, initial_guess_x)
            self.mp.SetInitialGuess(self.u, initial_guess_u)
            self.num_rho_initialized = 0
            self.num_mu_initialized = 0
            y_ref = initial_guess["y"]

            def set_logic_initial_guess(formula, y_ref, t):
                if isinstance(formula, (LinearPredicate, NonlinearPredicate)):
                    formula.rho_value = formula.robustness(y_ref, t)
                    self.mp.SetInitialGuess(formula.rho_var[0], formula.rho_value[0])
                    self.num_rho_initialized += 1
                else:
                    for i, subformula in enumerate(formula.subformula_list):
                        t_sub = formula.timesteps[i]
                        set_logic_initial_guess(subformula, y_ref, t + t_sub)
                    if formula.combination_type == "and":
                        formula.rho_value = min([subformula.rho_value for subformula in formula.subformula_list])
                        self.mp.SetInitialGuess(formula.rho_var[0], formula.rho_value[0])
                        self.num_rho_initialized += 1

                    elif formula.combination_type == "or":
                        formula.rho_value = max([subformula.rho_value for subformula in formula.subformula_list])
                        self.mp.SetInitialGuess(formula.rho_var[0], formula.rho_value[0])
                        self.num_rho_initialized += 1
                        if hasattr(formula, "mu_vars"):
                            mu_initial = np.zeros(len(formula.subformula_list))
                            max_index = np.argmax([subformula.rho_value for subformula in formula.subformula_list])
                            mu_initial[max_index] = 1.0
                            self.mp.SetInitialGuess(formula.mu_vars, mu_initial)
                            self.num_mu_initialized += len(formula.subformula_list)

            set_logic_initial_guess(self.spec, y_ref, 0)
            x0 = self.mp.initial_guess()
            assert not np.any(np.isnan(x0)), "Initial guess contains NaN values!"

        if self.verbose:
            print("Using solver: ", self.solver.solver_id().name())
            print("Number of decision variables: ", self.mp.num_vars())
            print("Start solving optimization problem...")

        t0 = time.time()
        res = self.solver.Solve(self.mp)
        if self.solver_type == "ipopt":
            solve_time = time.time() - t0
        elif self.solver_type == "snopt":
            solve_time = res.get_solver_details().solve_time

        if res.is_success():
            x = res.GetSolution(self.x)
            u = res.GetSolution(self.u)
            y = res.GetSolution(self.y)

            # Report solve time and robustness
            y = self.sys.g(x, u)
            rho = self.spec.robustness(y, 0)[0]
            optimal_cost = res.get_optimal_cost()
            if self.verbose:
                print("Optimal Solution Found!")
                print("Solve time: ", solve_time)
                print("Optimal robustness: ", rho)
                print("Optimal value: ", optimal_cost)

        else:
            if self.verbose:
                print("No solution found.")
            x = None
            u = None
            y = None
            rho = -np.inf
            optimal_cost = np.inf

        return (x, u, y, rho, optimal_cost, solve_time)

    def AddSTLConstraints(self):
        """
        Add the STL constraints

            (x,u) |= specification

        to the optimization problem, via the recursive introduction
        of binary variables for all subformulas in the specification.
        """
        # Recursively traverse the tree defined by the specification
        # to add constraints that define the STL robustness score
        self.spec.rho_var = [self.rho]
        self.num_rho_vars += 1
        self.AddSubformulaConstraints(self.spec, np.array([self.rho]), 0)

    def AddSubformulaConstraints(self, formula, rho, t):
        """
        Given an STLFormula (formula) and a continuous variable (rho),
        add constraints to the optimization problem such that rho is
        the robustness score for that formula.

        If the formula is a predicate (Ay-b>=0), this means that

            rho = A[x(t);u(t)] - b.

        If the formula is not a predicate, we recursively traverse the
        subformulas associated with this formula, adding new subformula
        robustness scores rho_i for each subformula and defining

            rho = min_i{ rho_i }

        if the subformulas are combined with conjunction and

            rho = max_i{ rho_i }

        if the subformulas are combined with disjuction.
        """
        # We're at the bottom of the tree, so add the predicate constraints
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
                rho_sub = self.mp.NewContinuousVariables(1)
                # Track total number of rho variables introduced
                self.num_rho_vars += 1
                t_sub = formula.timesteps[i]  # the timestep at which this formula
                # should hold
                subformula.rho_var = rho_sub
                self.AddSubformulaConstraints(subformula, rho_sub, t + t_sub)
                rho_subs.append(rho_sub)

            if formula.combination_type == "and":
                # rho = min(rho_subs)
                self._add_min_constraint(rho, rho_subs)

            else:  # combination_type == "or":
                # rho = max(rho_subs)
                self._add_max_constraint(rho, rho_subs)

    def _add_max_constraint(self, a, b_lst):
        """
        Add constraints to the optimization problem such that

            a ~= max(b_1,b_2,...,b_N)

        where b_lst = [b_1,b_2,...,b_N] useing a smooth approximation of
        the max operator.
        """
        if len(b_lst) == 1:
            self.mp.AddConstraint(eq(a, b_lst[0]))
        else:
            x = np.array(b_lst)
            exp = np.exp(self.k * x) + 1e-12  # avoid divide by zero error

            self.mp.AddConstraint(eq(a, np.sum(x * exp) / np.sum(exp)))

    def _add_min_constraint(self, a, b_lst):
        """
        Add constraints to the optimization problem such that

            a ~= max(b_1,b_2,...,b_N)

        where b_lst = [b_1,b_2,...,b_N] useing a smooth approximation of
        the min operator.
        """
        if len(b_lst) == 1:
            self.mp.AddConstraint(eq(a, b_lst[0]))
        else:
            x = np.hstack(b_lst)

            self.mp.AddConstraint(eq(a, -1.0 / float(self.k) * np.log(np.sum(np.exp(-self.k * x)))))

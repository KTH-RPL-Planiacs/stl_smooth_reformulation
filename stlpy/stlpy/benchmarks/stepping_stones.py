import numpy as np

from ..systems import DoubleIntegrator
from .base import BenchmarkScenario
from .common import (
    inside_circle_formula,
    inside_rectangle_formula,
    make_circle_patch,
    make_rectangle_patch,
    rectangle_center,
    rectangle_inscribed_radius,
)


class SteppingStones(BenchmarkScenario):
    r"""
    A 2D mobile robot with double integrator dynamics must
    navigate to a goal (:math:`\mathcal{G}`) while only stepping
    on certain predefined spaces (:math:`\mathcal{S}_i`):

    .. math::

        \varphi = G_{[0,T]} \left( \bigvee_{i}^{N_s} \mathcal{S}_i \right) \land
                  F_{[0,T]} \mathcal{G}

    :param num_stones:  The number of stepping stones :math:`N_s`
    :param T:           The specification time horizon
    :param seed:        (optional) The random seed for stone placement.
                        Default is None.
    """

    def __init__(self, num_stones, T, seed=None, nonlinear=False, circle_radius=None):
        self.T = T
        self.nonlinear = nonlinear

        # Set the seed for the random number generator (for reproducability)
        np.random.seed(seed)

        # Create the (randomly generated) set of stepping stones
        self.stones = []
        for i in range(num_stones):
            x = np.random.uniform(0, 9)  # keep within workspace
            y = np.random.uniform(0, 9)
            self.stones.append((x, x + 1, y, y + 1))

        # Specify the target/goal
        self.target = self.stones[-1]
        default_radii = [rectangle_inscribed_radius(stone) for stone in self.stones]
        if circle_radius is not None:
            default_radii = [float(circle_radius)] * len(self.stones)
        self.stone_circles = [(rectangle_center(stone), default_radii[i]) for i, stone in enumerate(self.stones)]

    def GetSpecification(self):
        stone_formulas = []
        if self.nonlinear:
            for center, radius in self.stone_circles:
                stone_formulas.append(inside_circle_formula(center, radius, 0, 1, 6))
        else:
            for stone in self.stones:
                stone_formulas.append(inside_rectangle_formula(stone, 0, 1, 6))

        on_any_stone = stone_formulas[0]
        for i in range(1, len(stone_formulas)):
            on_any_stone = on_any_stone | stone_formulas[i]

        # Specify that we much reach the target
        if self.nonlinear:
            reach_target = inside_circle_formula(self.stone_circles[-1][0], self.stone_circles[-1][1], 0, 1, 6)
        else:
            reach_target = inside_rectangle_formula(self.target, 0, 1, 6)

        # Put all of the constraints together in one specification
        specification = on_any_stone.always(0, self.T) & reach_target.eventually(0, self.T)

        return specification

    def GetSystem(self):
        return DoubleIntegrator(2)

    def add_to_plot(self, ax):
        n_stones = len(self.stones)

        if self.nonlinear:
            for i, (center, radius) in enumerate(self.stone_circles):
                color = "g" if i == n_stones - 1 else "orange"
                ax.add_patch(make_circle_patch(center, radius, color=color, alpha=0.5, zorder=-1))
        else:
            # Add rectangles for the stones
            for i in range(n_stones):
                if i < n_stones - 1:  # ordinary stepping stones are orange
                    ax.add_patch(make_rectangle_patch(*self.stones[i], color="orange", alpha=0.5, zorder=-1))
                else:  # the target is green
                    ax.add_patch(make_rectangle_patch(*self.stones[i], color="g", alpha=0.5, zorder=-1))

        # set the field of view
        ax.set_xlim((0, 10))
        ax.set_ylim((0, 10))
        ax.set_aspect("equal")

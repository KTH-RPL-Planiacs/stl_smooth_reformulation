from ..systems import DoubleIntegrator, PlanarQuadrotor
from .base import BenchmarkScenario
from .common import (
    inside_circle_formula,
    inside_rectangle_formula,
    make_circle_patch,
    make_rectangle_patch,
    outside_rectangle_formula,
)


class IfElse(BenchmarkScenario):

    def __init__(self, T=0, nonlinear=False, unicycle_dt=0.1, config=None):
        self.T = T
        self.nonlinear = nonlinear
        self.unicycle_dt = unicycle_dt

        # Conditional geometry from config (with sensible defaults)
        cfg = config or {}

        def _cfg_circle(name, default_center, default_radius):
            entry = cfg.get(name)
            if entry is None:
                return default_center, default_radius
            if isinstance(entry, dict):
                center = tuple(entry.get("center", default_center))
                radius = float(entry.get("radius", default_radius))
                return center, radius
            center, radius = entry
            return tuple(center), float(radius)

        self.mid_center, self.mid_radius = _cfg_circle("mid", (-3.0, 2.0), 0.5)
        self.goal1_center, self.goal1_radius = _cfg_circle("goal1", (3.0, 5.0), 0.5)
        self.goal2_center, self.goal2_radius = _cfg_circle("goal2", (0.0, 15.0), 0.5)
        self.obstacle2_center, self.obstacle2_radius = _cfg_circle("obstacle2", (0.0, 8.0), 5.0)

        # Analogous rectangles for linear version (converted from above circles)
        def _circle_to_bounds(center, radius):
            cx, cy = center
            r = radius
            return (cx - r, cx + r, cy - r, cy + r)

        self.mid_bounds = _circle_to_bounds(self.mid_center, self.mid_radius)
        self.goal1_bounds = _circle_to_bounds(self.goal1_center, self.goal1_radius)
        self.goal2_bounds = _circle_to_bounds(self.goal2_center, self.goal2_radius)
        self.obstacle2_bounds = _circle_to_bounds(self.obstacle2_center, self.obstacle2_radius)

    def GetSpecification(self):
        if self.nonlinear:
            # Circular predicates
            at_mid = inside_circle_formula(self.mid_center, self.mid_radius, 0, 2, 6, name="midpoint").eventually(
                0, self.T
            )
            at_goal1 = inside_circle_formula(self.goal1_center, self.goal1_radius, 0, 2, 6, name="goal 1").eventually(
                0, self.T
            )
            at_goal2 = inside_circle_formula(self.goal2_center, self.goal2_radius, 0, 2, 6, name="goal 2").eventually(
                0, self.T
            )
            not_at_obst2 = (
                inside_circle_formula(self.obstacle2_center, self.obstacle2_radius, 0, 2, 6, name="obstacle 2")
                .negation()
                .always(0, self.T)
            )

            branch_uses_mid = at_mid.implies(at_goal1)
            branch_avoids_mid = at_mid.negation().implies(at_goal2 & not_at_obst2)
            return branch_uses_mid & branch_avoids_mid

        # Rectangular predicates (linear analog)
        # For the linear (double integrator) system, position dims are (0,1) and d=4
        at_mid_rect = inside_rectangle_formula(self.mid_bounds, 0, 1, 4, name="midpoint").eventually(0, self.T)
        at_goal1_rect = inside_rectangle_formula(self.goal1_bounds, 0, 1, 4, name="goal 1").eventually(0, self.T)
        at_goal2_rect = inside_rectangle_formula(self.goal2_bounds, 0, 1, 4, name="goal 2").eventually(0, self.T)
        not_at_obst2_rect = outside_rectangle_formula(self.obstacle2_bounds, 0, 1, 4, name="obstacle 2").always(
            0, self.T
        )

        branch_uses_mid = at_mid_rect.implies(at_goal1_rect)
        branch_avoids_mid = at_mid_rect.negation().implies(at_goal2_rect & not_at_obst2_rect)
        return branch_uses_mid & branch_avoids_mid

    def GetSystem(self):
        if self.nonlinear:
            # Use planar quadrotor dynamics for nonlinear case
            return PlanarQuadrotor()
        else:
            # Linear double integrator in 2D (x,y)
            return DoubleIntegrator(2)

    def add_to_plot(self, ax):
        if self.nonlinear:
            # Circles for conditional scenario
            ax.add_patch(make_circle_patch(self.obstacle2_center, self.obstacle2_radius, color="k", alpha=0.25))
            ax.add_patch(make_circle_patch(self.mid_center, self.mid_radius, color="orange", alpha=0.6))
            ax.add_patch(make_circle_patch(self.goal1_center, self.goal1_radius, color="green", alpha=0.5))
            ax.add_patch(make_circle_patch(self.goal2_center, self.goal2_radius, color="green", alpha=0.5))
        else:
            # Rectangles for conditional scenario
            ax.add_patch(make_rectangle_patch(*self.obstacle2_bounds, color="k", alpha=0.25))
            ax.add_patch(make_rectangle_patch(*self.mid_bounds, color="orange", alpha=0.6))
            ax.add_patch(make_rectangle_patch(*self.goal1_bounds, color="green", alpha=0.5))
            ax.add_patch(make_rectangle_patch(*self.goal2_bounds, color="green", alpha=0.5))

        # set the field of view
        ax.set_xlim((-10, 10))
        ax.set_ylim((-1, 15))
        ax.set_aspect("equal")

from stlpy.benchmarks.base import BenchmarkScenario
from stlpy.benchmarks.common import inside_circle_formula, make_circle_patch
from stlpy.systems import Unicycle


class NestedNonlinear(BenchmarkScenario):
    def __init__(self, T):
        self.mu1_center = (0, 1.6)
        self.mu1_radius = 1
        self.mu2_center = (0.0, -1.2)
        self.mu2_radius = 1
        self.mu3_center = (-1.2, 0.1)
        self.mu3_radius = 1.4
        self.mu4_center = (0, 0.0)  # no-go zone
        self.mu4_radius = 1
        self.mu5_center = (2.5, -1)
        self.mu5_radius = 1
        self.T = T

    def GetSpecification(self):
        def _scale_interval(a, b, T_ref=20):
            lb = int(a * self.T / T_ref)
            ub = int(b * self.T / T_ref)
            lb = max(0, min(self.T, lb))
            ub = max(0, min(self.T, ub))
            if lb > ub:
                lb = ub
            return lb, ub

        mu1 = inside_circle_formula(self.mu1_center, self.mu1_radius, 0, 1, 3, name="mu1")
        e1_l, e1_u = _scale_interval(2, 3)
        a1_l, a1_u = _scale_interval(0, 1)
        # print("frag1: eventually [%d, %d], always [%d, %d]" % (e1_l, e1_u, a1_l, a1_u))
        frag1 = mu1.eventually(e1_l, e1_u).always(a1_l, a1_u)

        mu2 = inside_circle_formula(self.mu2_center, self.mu2_radius, 0, 1, 3, name="mu2")
        a2_l, a2_u = _scale_interval(1, 2)
        e2_l, e2_u = _scale_interval(6, 7)
        # print("frag2: eventually [%d, %d], always [%d, %d]" % (e2_l, e2_u, a2_l, a2_u))
        frag2 = mu2.always(a2_l, a2_u).eventually(e2_l, e2_u)

        mu3 = inside_circle_formula(self.mu3_center, self.mu3_radius, 0, 1, 3, name="mu3")
        u3_l, u3_u = _scale_interval(1, 4)
        e3_l, e3_u = _scale_interval(11, 14)
        # print("frag3: until [%d, %d], eventually [%d, %d]" % (u3_l, u3_u, e3_l, e3_u))
        frag3 = mu3.until(mu1, u3_l, u3_u).eventually(e3_l, e3_u)

        mu4 = inside_circle_formula(self.mu4_center, self.mu4_radius, 0, 1, 3, name="mu4")
        a4_l, a4_u = _scale_interval(0, 20)
        # print("frag4: always [%d, %d]" % (a4_l, a4_u))
        frag4 = mu4.negation().always(a4_l, a4_u)

        mu5 = inside_circle_formula(self.mu5_center, self.mu5_radius, 0, 1, 3, name="mu5")
        e5_l, e5_u = _scale_interval(15, 20)
        # print("frag5: eventually [%d, %d]" % (e5_l, e5_u))
        frag5 = mu5.eventually(e5_l, e5_u)
        spec = frag1 & frag2 & frag3 & frag4 & frag5
        return spec

    def GetSystem(self):
        sys = Unicycle(dt=0.5)
        return sys

    def add_to_plot(self, ax):
        mu1 = make_circle_patch(self.mu1_center, self.mu1_radius, color='black', alpha=0.5, fill=False)
        mu2 = make_circle_patch(self.mu2_center, self.mu2_radius, color='black', alpha=0.5, fill=False)
        mu3 = make_circle_patch(self.mu3_center, self.mu3_radius, color='black', alpha=0.5, fill=False)
        mu4 = make_circle_patch(self.mu4_center, self.mu4_radius, color='grey', alpha=0.8, fill=True)
        mu5 = make_circle_patch(self.mu5_center, self.mu5_radius, color='black', alpha=0.5, fill=False)
        ax.add_patch(mu1)
        ax.add_patch(mu2)
        ax.add_patch(mu3)
        ax.add_patch(mu4)
        ax.add_patch(mu5)

        # set the field of view
        ax.set_xlim((-4, 4))
        ax.set_ylim((-3.5, 4.5))
        ax.set_xlabel('$p_x$', fontsize=16)
        ax.set_ylabel('$p_y$', fontsize=16)
        ax.set_aspect('equal')

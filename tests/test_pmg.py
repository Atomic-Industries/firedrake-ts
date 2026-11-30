"""p-multigrid (``firedrake.P1PC``) must work under a ``DAESolver``.

PMG coarsens the Jacobian of the stage solve, ``sigma*dF/du_t + dF/du``, where the
shift ``sigma`` is set by the time integrator at each step. Its coarse level must
be the P1 discretization of that shifted operator, at the current state.
"""

from firedrake import *

import firedrake_ts

PMG = {
    "pc_type": "python",
    "pc_python_type": "firedrake.P1PC",
    "pmg_mg_coarse_pc_type": "lu",
}

P1PC = {
    "ts_type": "beuler",
    "ts_adapt_type": "none",
    "ts_time_step": 0.05,
    "snes_type": "ksponly",
    "ksp_type": "cg",
    "ksp_rtol": 1e-10,
    **PMG,
}


def _heat(mesh, k=lambda _: 1):
    """The heat equation, with conductivity ``k(u)``, on a P2 space of
    ``mesh``."""
    V = FunctionSpace(mesh, "CG", 2)
    u, udot, v = Function(V), Function(V), TestFunction(V)
    F = inner(udot, v) * dx + k(u) * inner(grad(u), grad(v)) * dx - v * dx
    bc = DirichletBC(V, 0, "on_boundary")
    return firedrake_ts.DAEProblem(F, u, udot, (0.0, 1.0), bcs=bc), u


def test_p1pc_default_coarse_mat_type():
    """Without a coarse matrix type, PMG falls back on the matrix type of the
    context, and the solve matches a direct one."""
    mesh = UnitSquareMesh(8, 8)
    solutions = []
    for pc in ({"pc_type": "lu"}, {}):
        problem, u = _heat(mesh)
        parameters = {**P1PC, **pc, "ts_max_time": 0.1}
        solver = firedrake_ts.DAESolver(problem, solver_parameters=parameters)
        solver.solve()
        assert solver.ts.getStepNumber() == 2
        solutions.append(u)
    direct, multigrid = solutions
    assert errornorm(direct, multigrid) < 1e-8 * norm(direct)

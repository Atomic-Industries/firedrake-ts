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

NEWTON = {"snes_type": "newtonls", "snes_rtol": 1e-10}


def _heat(mesh, k=lambda _: 1):
    """The heat equation, with conductivity ``k(u)``, on a P2 space of
    ``mesh``."""
    V = FunctionSpace(mesh, "CG", 2)
    u, udot, v = Function(V), Function(V), TestFunction(V)
    F = inner(udot, v) * dx + k(u) * inner(grad(u), grad(v)) * dx - v * dx
    bc = DirichletBC(V, 0, "on_boundary")
    return firedrake_ts.DAEProblem(F, u, udot, (0.0, 1.0), bcs=bc), u


def _conductivity(u):
    """A conductivity that depends on the state, ``k(u) = 1 + 4u²``."""
    return 1 + 4 * u**2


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


def _coarse_operator(ksp):
    """The operator of the coarsest level of the P1PC of ``ksp``."""
    pmg = ksp.getPC().getPythonContext().ppc
    return pmg.getMGCoarseSolve().getOperators()[0]


def _p1_jacobian(mesh, k):
    """The P1 discretization, with zero Dirichlet rows, of the Jacobian
    ``sigma*M + d/du[k(u) grad(u)·grad(v)]``, as a function of the shift
    ``sigma`` and of a state ``u`` to interpolate."""
    P1 = FunctionSpace(mesh, "CG", 1)
    uc, sigma = Function(P1), Constant(0.0)
    p, q = TrialFunction(P1), TestFunction(P1)
    Fc = k(uc) * inner(grad(uc), grad(q)) * dx
    Jc = sigma * inner(p, q) * dx + derivative(Fc, uc, p)
    bc = DirichletBC(P1, 0, "on_boundary")

    def evaluate(shift, u):
        sigma.assign(shift)
        uc.interpolate(u)
        return assemble(Jc, bcs=bc).petscmat

    return evaluate


def _relative_difference(A, B):
    """``‖A - B‖_F / ‖B‖_F`` of two assembled matrices."""
    difference = A.copy()
    difference.axpy(-1.0, B)
    return difference.norm() / B.norm()


def _monitor_coarse_operator(ksp, coarse_operator, reference):
    """Record, at the start of each solve of ``ksp``, the relative difference
    between ``coarse_operator(ksp)`` and ``reference()``."""
    differences = []

    def monitor(ksp, iteration, _):
        if iteration == 0:
            difference = _relative_difference(coarse_operator(ksp), reference())
            differences.append(difference)

    ksp.setMonitor(monitor)
    return differences


def test_coarse_operator_follows_a_nonlinear_state():
    """With a conductivity that depends on the state, the coarse operator of
    every linear solve, at each Newton iteration of each step, is the P1
    Jacobian at the current state and the shift ``1/dt`` of backward Euler."""
    mesh = UnitSquareMesh(8, 8)
    problem, u = _heat(mesh, _conductivity)
    x, y = SpatialCoordinate(mesh)
    u.interpolate(sin(pi * x) * sin(pi * y))
    dt = P1PC["ts_time_step"]
    parameters = {
        **P1PC,
        **NEWTON,
        "ts_max_time": 0.2,
        "pmg_mg_coarse_mat_type": "aij",
    }
    solver = firedrake_ts.DAESolver(problem, solver_parameters=parameters)

    jacobian = _p1_jacobian(mesh, _conductivity)
    differences = _monitor_coarse_operator(
        solver.snes.getKSP(), _coarse_operator, lambda: jacobian(1 / dt, u)
    )
    solver.solve()
    assert solver.ts.getStepNumber() == 4
    assert len(differences) > 4
    assert max(differences) < 1e-14


def test_p1pc_on_a_field_split_follows_the_shift_and_state():
    """P1PC on the nonlinear block of a field split coarsens that block at
    the shift of the integrator and the current state, and the context of
    each split holds that shift.

    The two fields have different elements, because Firedrake gives
    subspaces of the same element one DM, and so one application context."""
    mesh = UnitSquareMesh(8, 8)
    V = FunctionSpace(mesh, "CG", 2)
    W = V * FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    w, wdot = Function(W), Function(W)
    w.subfunctions[0].interpolate(sin(pi * x) * sin(pi * y))
    (a, b), (adot, bdot) = split(w), split(wdot)
    va, vb = TestFunctions(W)
    F = (
        inner(adot, va) * dx
        + _conductivity(a) * inner(grad(a), grad(va)) * dx
        - inner(b, va) * dx
        + inner(bdot, vb) * dx
        + inner(grad(b), grad(vb)) * dx
        - vb * dx
    )
    bcs = [DirichletBC(W.sub(i), 0, "on_boundary") for i in range(2)]
    problem = firedrake_ts.DAEProblem(F, w, wdot, (0.0, 1.0), bcs=bcs)
    dt = 0.05
    solver = firedrake_ts.DAESolver(
        problem,
        solver_parameters={
            **NEWTON,
            "ts_type": "beuler",
            "ts_adapt_type": "none",
            "ts_time_step": dt,
            "ts_max_time": 0.1,
            "ksp_type": "gmres",
            "ksp_rtol": 1e-10,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "additive",
            "fieldsplit_0_ksp_type": "preonly",
            **{f"fieldsplit_0_{key}": value for key, value in PMG.items()},
            "fieldsplit_0_pmg_mg_coarse_mat_type": "aij",
            "fieldsplit_1_ksp_type": "preonly",
            "fieldsplit_1_pc_type": "lu",
        },
    )

    def coarse_operator(ksp):
        block, _ = ksp.getPC().getFieldSplitSubKSP()
        return _coarse_operator(block)

    jacobian = _p1_jacobian(mesh, _conductivity)
    differences = _monitor_coarse_operator(
        solver.snes.getKSP(),
        coarse_operator,
        lambda: jacobian(1 / dt, w.subfunctions[0]),
    )
    solver.solve()
    assert solver.ts.getStepNumber() == 2
    assert len(differences) > 2
    assert max(differences) < 1e-14

    splits = [ctx for ctxs in solver._ctx._splits.values() for ctx in ctxs]
    assert splits
    assert all(ctx._shift is problem.shift for ctx in splits)

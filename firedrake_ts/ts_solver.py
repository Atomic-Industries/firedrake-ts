from contextlib import ExitStack
from functools import cached_property
from itertools import chain

import ufl
from firedrake import dmhooks, function, slate, solving, ufl_expr
from firedrake.assemble import _get_mat_type
from firedrake.bcs import DirichletBC
from firedrake.petsc import PETSc
from petsctools import OptionsManager

from firedrake_ts.solving_utils import _TSContext, check_ts_convergence

# PETSC_ERR_PYTHON, include/petscsystypes.h. libpetsc4py wraps any exception
# raised inside a Python callback with this code.
_PETSC_ERR_PYTHON = 101


def check_pde_args(F, G, J, Jp):
    if not isinstance(F, (ufl.BaseForm, slate.TensorBase)):
        raise TypeError(
            f"Provided residual is a '{type(F).__name__}', "
            "not a BaseForm or Slate Tensor"
        )
    if len(F.arguments()) != 1:
        raise ValueError("Provided residual is not a linear form")
    if G is not None and not isinstance(G, (ufl.BaseForm, slate.TensorBase)):
        raise TypeError(
            f"Provided G residual is a '{type(G).__name__}', "
            "not a BaseForm or Slate Tensor"
        )
    if G is not None and len(G.arguments()) != 1:
        raise ValueError("Provided G residual is not a linear form")
    if not isinstance(J, (ufl.BaseForm, slate.TensorBase)):
        raise TypeError(
            f"Provided Jacobian is a '{type(J).__name__}', "
            "not a BaseForm or Slate Tensor"
        )
    if len(J.arguments()) != 2:
        raise ValueError("Provided Jacobian is not a bilinear form")
    if Jp is not None and not isinstance(Jp, (ufl.BaseForm, slate.TensorBase)):
        raise TypeError(
            f"Provided preconditioner is a '{type(Jp).__name__}', "
            "not a BaseForm or Slate Tensor"
        )
    if Jp is not None and len(Jp.arguments()) != 2:
        raise ValueError("Provided preconditioner is not a bilinear form")


def is_form_consistent(is_linear, bcs):
    # Check form style consistency
    if not (
        is_linear == all(bc.is_linear for bc in bcs if not isinstance(bc, DirichletBC))
        or not is_linear
        == all(not bc.is_linear for bc in bcs if not isinstance(bc, DirichletBC))
    ):
        raise TypeError(
            "Form style mismatch: some forms are given in 'F == 0' style, "
            "but others are given in 'A == b' style."
        )


class DAEProblem:
    r"""Nonlinear variational problem in DAE form F(u̇, u, t) = G(u, t)."""

    def __init__(
        self,
        F,
        u,
        udot,
        tspan,
        time=None,
        bcs=None,
        J=None,
        Jp=None,
        form_compiler_parameters=None,
        is_linear=False,
        G=None,
    ):
        r"""
        :param F: the nonlinear form
        :param u: the :class:`.Function` to solve for
        :param udot: the :class:`.Function` for time derivative
        :param tspan: the tuple for start time and end time
        :param time: the :class:`.Constant` for time-dependent weak forms
        :param bcs: the boundary conditions (optional)
        :param J: the Jacobian ``J = sigma*dF/du̇ + dF/du`` (optional).
                 Either a form, or a callable taking the shift ``sigma`` and
                 returning the form, e.g.
                 ``J=lambda sigma: sigma * mass + stiffness``.
        :param Jp: a form used for preconditioning the linear system,
                 optional, if not supplied then the Jacobian itself
                 will be used. Accepts the same callable-of-``sigma`` form
                 as ``J``.
        :param dict form_compiler_parameters: parameters to pass to the form
            compiler (optional)
        :is_linear: internally used to check if all domain/bc forms
            are given either in 'A == b' style or in 'F == 0' style.
        :param G: G(t, u) term that will be treated explicitly
            when using an IMEX method for solving F(u̇, u, t) = G(u, t).
            If G is `None` the G(u, t) term in the equation is considered to
            be equal to zero.
        """
        from firedrake import Constant

        self.bcs = solving._extract_bcs(bcs)
        # Check form style consistency
        self.is_linear = is_linear
        is_form_consistent(self.is_linear, self.bcs)
        self.Jp_eq_J = Jp is None

        self.u_restrict = u
        # A DAE has no objective for SNES to minimize, and its spaces keep the
        # Dirichlet nodes. _SNESContext reads both, as it would from a
        # NonlinearVariationalProblem.
        self.E = None
        self.restrict = False
        self.udot = udot
        self.tspan = tspan
        self.F = F
        # A zero G, such as the split of G in a field where it has no term,
        # is no G: derivative() cannot differentiate a ZeroBaseForm.
        self.G = None if isinstance(G, ufl.ZeroBaseForm) else G

        if not isinstance(self.u_restrict, function.Function):
            raise TypeError(
                f"Provided solution is a '{type(self.u_restrict).__name__}', "
                "not a Function"
            )
        if not isinstance(self.udot, function.Function):
            raise TypeError(
                f"Provided time derivative is a '{type(self.udot).__name__}', "
                "not a Function"
            )

        # current value of time that may be used in weak form
        self.time = time or Constant(0.0)
        # timeshift value provided by the solver
        self.shift = Constant(1.0)

        self.J = self._resolve_jacobian(
            J,
            default=lambda: (
                self.shift * ufl_expr.derivative(F, udot) + ufl_expr.derivative(F, u)
            ),
        )
        self.Jp = self._resolve_jacobian(Jp)

        # Derive the Jacobian for the G residual
        self.dGdu = ufl_expr.derivative(self.G, u) if self.G is not None else None

        # Argument checking
        check_pde_args(self.F, self.G, self.J, self.Jp)

        # Store form compiler parameters
        self.form_compiler_parameters = form_compiler_parameters
        self._constant_jacobian = False
        self._constant_rhs_jacobian = False

    def _resolve_jacobian(self, J, default=None):
        """A supplied Jacobian, calling it with the shift if it is a factory."""
        if J is None:
            return default() if default is not None else None
        if isinstance(J, (ufl.BaseForm, slate.TensorBase)):
            return J
        if callable(J):
            return J(self.shift)
        return J

    def rediscretise(self, F=None, **kwargs):
        r"""The linear system of one implicit stage, rediscretised.

        p-multigrid builds each coarse level through this method. A stage of
        an implicit integrator solves a system in the Jacobian
        ``J = sigma*dF/du̇ + dF/du``, whose forms hold the shift ``sigma`` of
        the integrator and the time derivative ``u̇``. The rediscretised
        problem keeps both, so a coarse level follows the shift of each
        step. ``u̇`` stays on the fine space, which suits a coarsening in
        degree, where the fine and coarse spaces share one mesh.

        :param F: the residual of the new problem. A stage residual cannot be
            rediscretised from ``F(u̇, u)`` alone, because the integrator ties
            ``u̇`` to ``u``, so ``F`` is required: p-multigrid as a
            preconditioner passes a zero form, and p-multigrid as a nonlinear
            solver, which would need a coarse residual, is not supported.
        :param kwargs: the other arguments of
            :meth:`~.NonlinearVariationalProblem.rediscretise`.
        :returns: a :class:`~.NonlinearVariationalProblem`.
        """
        from firedrake import NonlinearVariationalProblem

        if F is None:
            raise NotImplementedError(
                "A DAEProblem rediscretises only the Jacobian of a stage; "
                "pass the residual F of the new problem."
            )
        stage = NonlinearVariationalProblem(
            self.F,
            self.u_restrict,
            bcs=self.bcs,
            J=self.J,
            Jp=self.Jp,
            form_compiler_parameters=self.form_compiler_parameters,
            is_linear=self.is_linear,
        )
        return stage.rediscretise(F=F, **kwargs)

    def dirichlet_bcs(self):
        for bc in self.bcs:
            yield from bc.dirichlet_bcs()

    @cached_property
    def dm(self):
        return self.u_restrict.function_space().dm


class DAESolver(OptionsManager):
    r"""Solves a :class:`DAEProblem`."""

    def __init__(self, problem, **kwargs):
        r"""
        :arg problem: A :class:`DAEProblem` to solve.
        :kwarg nullspace: an optional :class:`.VectorSpaceBasis` (or
               :class:`.MixedVectorSpaceBasis`) spanning the null
               space of the operator.
        :kwarg transpose_nullspace: as for the nullspace, but used to
               make the right hand side consistent.
        :kwarg near_nullspace: as for the nullspace, but used to
               specify the near nullspace (for multigrid solvers).
        :kwarg solver_parameters: Solver parameters to pass to PETSc.
               This should be a dict mapping PETSc options to values.
        :kwarg appctx: A dictionary containing application context that
               is passed to the preconditioner if matrix-free.
        :kwarg options_prefix: an optional prefix used to distinguish
               PETSc options.  If not provided a unique prefix will be
               created.  Use this option if you want to pass options
               to the solver from the command line in addition to
               through the ``solver_parameters`` dict.
        :kwarg pre_jacobian_callback: A user-defined function that will
               be called immediately before Jacobian assembly. This can
               be used, for example, to update a coefficient function
               that has a complicated dependence on the unknown solution.
        :kwarg pre_function_callback: As above, but called immediately
               before residual assembly.
        :kwarg post_jacobian_callback: As above, but called after the
               Jacobian has been assembled.
        :kwarg post_function_callback: As above, but called immediately
               after residual assembly.
        :kwarg monitor_callback: A user-defined function that will
               be used at every timestep to display the iteration's progress.
        :kwarg project_rhs: If True (the default) the right-hand-side term
               ``G`` is projected through a mass matrix solve. Only meaningful
               when the problem supplies a ``G``; not supported as False in
               that case, since an unprojected ``G`` is a raw dual vector
               while a TS's ``RHSFunction`` is a state-space derivative.
        :kwarg rhs_projection_parameters: Solver parameters for that mass
               matrix solve, as a dict mapping PETSc options to values.
               Defaults to a direct solve. These may equivalently be set from
               the command line under the ``rhs_projection_solver_`` prefix.
        Example usage of the ``solver_parameters`` option: to set the
        nonlinear solver type to just use a linear solver, use
        .. code-block:: python
            {'snes_type': 'ksponly'}
        PETSc flag options (where the presence of the option means something) should
        be specified with ``None``.
        For example:
        .. code-block:: python
            {'snes_monitor': None}
        To use the ``pre_jacobian_callback`` or ``pre_function_callback``
        functionality, the user-defined function must accept the current
        solution and the current time derivative as a petsc4py Vec. Example
        usage is given below:
        .. code-block:: python
            def update_diffusivity(current_solution, current_time_derivative):
                with cursol.dat.vec_wo as v:
                    current_solution.copy(v)
                solve(trial*test*dx == dot(grad(cursol), grad(test))*dx, diffusivity)
            solver = DAESolver(problem, pre_jacobian_callback=update_diffusivity)
        """
        assert isinstance(problem, DAEProblem)

        parameters = kwargs.get("solver_parameters")
        if "parameters" in kwargs:
            raise TypeError("Use solver_parameters, not parameters")
        nullspace = kwargs.get("nullspace")
        nullspace_T = kwargs.get("transpose_nullspace")
        near_nullspace = kwargs.get("near_nullspace")
        options_prefix = kwargs.get("options_prefix")
        pre_j_callback = kwargs.get("pre_jacobian_callback")
        pre_f_callback = kwargs.get("pre_function_callback")
        post_j_callback = kwargs.get("post_jacobian_callback")
        post_f_callback = kwargs.get("post_function_callback")
        monitor_callback = kwargs.get("monitor_callback")
        project_rhs = kwargs.get("project_rhs", True)
        rhs_projection_parameters = kwargs.get("rhs_projection_parameters")

        self.nullspace = nullspace
        self.near_nullspace = near_nullspace
        self.nullspace_T = nullspace_T

        super().__init__(parameters, options_prefix)

        # Resolve the defaults here, as assembly would: PMG takes the mat_type
        # of the context as the default of its levels.
        mat_type, sub_mat_type = _get_mat_type(
            self.parameters.get("mat_type"),
            self.parameters.get("sub_mat_type"),
            problem.J.arguments(),
        )
        pmat_type = self.parameters.get("pmat_type", mat_type)
        sub_pmat_type = self.parameters.get("sub_pmat_type")
        matfree = mat_type == "matfree"
        pmatfree = pmat_type == "matfree"

        appctx = kwargs.get("appctx")

        ctx = _TSContext(
            problem,
            mat_type=mat_type,
            pmat_type=pmat_type,
            sub_mat_type=sub_mat_type,
            sub_pmat_type=sub_pmat_type,
            appctx=appctx,
            pre_jacobian_callback=pre_j_callback,
            pre_function_callback=pre_f_callback,
            post_jacobian_callback=post_j_callback,
            post_function_callback=post_f_callback,
            options_prefix=self.options_prefix,
            project_rhs=project_rhs,
            rhs_projection_parameters=rhs_projection_parameters,
        )

        # No preconditioner by default for matrix-free
        if (problem.Jp is not None and pmatfree) or matfree:
            self.set_default_parameter("pc_type", "none")
        elif ctx.is_mixed:
            # Mixed problem, use jacobi pc if user has not supplied
            # one.
            self.set_default_parameter("pc_type", "jacobi")
        self.set_default_parameter("ts_max_snes_failures", -1)

        self.ts = PETSc.TS().create(comm=problem.dm.comm)
        self.snes = self.ts.getSNES()

        self._problem = problem

        self._ctx = ctx
        self._work = problem.u_restrict.dof_dset.layout_vec.duplicate()

        self.ts.setDM(problem.dm)
        self.ts.setMonitor(monitor_callback)

        self.ts.setTime(problem.tspan[0])
        self.ts.setMaxTime(problem.tspan[1])

        if problem.G is None:
            # If G is not provided set the equation type as implicit
            # leave a default type otherwise
            self.ts.setEquationType(PETSc.TS.EquationType.IMPLICIT)
        else:
            # If G is provided use the arkimex solver
            self.set_default_parameter("ts_type", "arkimex")

        self.set_default_parameter("ts_exact_final_time", "stepover")
        # allow a certain number of failures (step will be rejected and retried)
        # self.set_default_parameter("ts_max_snes_failures", 5)

        self._set_problem_eval_funcs(
            ctx, problem, nullspace, nullspace_T, near_nullspace
        )

        # Set from options now. We need the
        # DM with an app context in place so that if the DM is active
        # on a subKSP the context is available.
        dm = self.ts.getDM()
        with dmhooks.add_hooks(dm, self, appctx=self._ctx, save=False):
            self.set_from_options(self.ts)

        # Used for custom grid transfer.
        self._transfer_operators = ()
        self._setup = False
        self._step_loop_started = False

    def _set_problem_eval_funcs(
        self, ctx, problem, nullspace, nullspace_T, near_nullspace
    ):
        r"""
        :arg ctx: A :class:`_TSContext` that contains the residual evaluations
        :arg problem: A :class:`DAEProblem` to solve.
        :arg nullspace: an optional :class:`.VectorSpaceBasis` (or
               :class:`.MixedVectorSpaceBasis`) spanning the null
               space of the operator.
        :arg nullspace_T: as for the nullspace, but used to
               make the right hand side consistent.
        :arg near_nullspace: as for the nullspace, but used to
               specify the near nullspace (for multigrid solvers).
        """
        ctx.set_ifunction(self.ts)
        ctx.set_ijacobian(self.ts)
        ctx.set_rhs_function(self.ts)
        ctx.set_rhs_jacobian(self.ts)
        ctx.set_nullspace(
            nullspace,
            problem.J.arguments()[0].function_space()._ises,
            transpose=False,
            near=False,
        )
        ctx.set_nullspace(
            nullspace_T,
            problem.J.arguments()[1].function_space()._ises,
            transpose=True,
            near=False,
        )
        ctx.set_nullspace(
            near_nullspace,
            problem.J.arguments()[0].function_space()._ises,
            transpose=False,
            near=True,
        )
        ctx._nullspace = nullspace
        ctx._nullspace_T = nullspace_T
        ctx._near_nullspace = near_nullspace

    def set_stage_limiter(self, limiter):
        r"""Register a limiter fired on each explicit substage value.

        PETSc constructs the stepper itself from ``-ts_python_type``, so the
        caller never holds a reference to it; this forwards to that instance.

        :arg limiter: a callable taking the stage-value ``Vec`` and modifying
            it in place. It is called before anything consumes the value.
        """
        if self.ts.getType() != PETSc.TS.Type.PYTHON:
            raise ValueError(
                f"a stage limiter requires ts_type 'python' with "
                f"ts_python_type set to a Shu-Osher stepper; this TS is "
                f"'{self.ts.getType()}', whose stage values are not "
                f"available in a form a limiter can soundly act on"
            )
        context = self.ts.getPythonContext()
        if not hasattr(context, "set_stage_limiter"):
            raise ValueError(
                f"{type(context).__name__} does not support stage limiters"
            )
        context.set_stage_limiter(limiter)

    def set_transfer_manager(self, manager):
        r"""Set the object that manages transfer between grid levels.
        Typically a :class:`~.TransferManager` object.
        :arg manager: Transfer manager, should conform to the
            TransferManager interface.
        :raises ValueError: if called after the transfer manager is setup.
        """
        self._ctx.transfer_manager = manager

    def _prepare_solve(self):
        r"""One-time setup shared by :meth:`solve` and the first :meth:`step`.

        Checks the ``G`` residual vanishes on algebraic rows, (re-)registers
        the IFunction/IJacobian/RHS callbacks and nullspaces, and applies the
        problem's Dirichlet BCs to the current solution.

        :returns: the TS's DM, which the caller passes to
            :func:`dmhooks.add_hooks`.
        """
        with self.inserted_options():
            self._ctx._check_G_vanishes_on_algebraic_rows()

        self._set_problem_eval_funcs(
            self._ctx,
            self._problem,
            self.nullspace,
            self.nullspace_T,
            self.near_nullspace,
        )
        # Make sure appcontext is attached to the DM before we solve.
        dm = self.ts.getDM()
        for dbc in self._problem.dirichlet_bcs():
            dbc.apply(self._problem.u_restrict)
        return dm

    def _guarded_ts_call(self, call):
        r"""Run one PETSc TS driving call with ``TSPYTHON`` exception handling.

        Shared by :meth:`solve` (``ts.solve``) and :meth:`step` (``ts.step``).

        :arg call: a zero-argument callable making the actual TS call.
        """
        self._clear_python_stepper_error()
        try:
            call()
        except PETSc.Error as exc:
            original = (
                self._python_stepper_error() if exc.ierr == _PETSC_ERR_PYTHON else None
            )
            if original is not None:
                raise original from exc
            raise

    def solve(self, bounds=None):
        r"""Solve the time-dependent variational problem.
        :arg bounds: Optional bounds on the solution (lower, upper).
            ``lower`` and ``upper`` must both be
            :class:`~.Function`\s. or :class:`~.Vector`\s.
        .. note::
           If bounds are provided the ``snes_type`` must be set to
           ``vinewtonssls`` or ``vinewtonrsls``.
        """
        dm = self._prepare_solve()

        if bounds is not None:
            lower, upper = bounds
            with lower.dat.vec_ro as lb, upper.dat.vec_ro as ub:
                self.snes.setVariableBounds(lb, ub)

        work = self._work
        with self._problem.u_restrict.dat.vec as u:
            u.copy(work)
            with ExitStack() as stack:
                # Ensure options database has full set of options (so monitors
                # work right)
                for ctx in chain(
                    (
                        self.inserted_options(),
                        dmhooks.add_hooks(dm, self, appctx=self._ctx),
                    ),
                    self._transfer_operators,
                ):
                    stack.enter_context(ctx)
                self._guarded_ts_call(lambda: self.ts.solve(work))
            work.copy(u)
        self._setup = True
        check_ts_convergence(self.ts)

    def step(self):
        r"""Advance to the next *accepted* PETSc ``TS`` step.

        Wraps one call to ``TS.step()`` (PETSc's ``TSStep()``): PETSc
        retries internally on a rejected attempt and only returns once a
        step has been accepted or it reaches max feval.

        ``TSStep()`` does not stop itself at ``tspan[1]``: a step straddling
        the end time is taken in full and may land past it (like
        ``ts_exact_final_time="stepover"``).

        The accepted state lives in ``self.ts.getSolution()`` after each
        call.

        :returns: ``True`` if the step was accepted. ``False`` if PETSc
            exhausted its retry budget without accepting one.
        """
        if self._step_loop_started:
            dm = self.ts.getDM()
        else:
            dm = self._prepare_solve()
            with self._problem.u_restrict.dat.vec as u:
                u.copy(self._work)
            self.ts.setSolution(self._work)
            self._step_loop_started = True

        with ExitStack() as stack:
            for ctx in chain(
                (
                    self.inserted_options(),
                    dmhooks.add_hooks(dm, self, appctx=self._ctx),
                ),
                self._transfer_operators,
            ):
                stack.enter_context(ctx)
            self._guarded_ts_call(self.ts.step)

        return self.ts.getConvergedReason() >= 0

    def _python_stepper_context(self):
        """The Python context of a ``TSPYTHON`` stepper, or ``None``."""
        if self.ts.getType() != PETSc.TS.Type.PYTHON:
            return None
        try:
            return self.ts.getPythonContext()
        except PETSc.Error:
            return None

    def _python_stepper_error(self):
        """The exception a TSPYTHON stepper recorded, if any."""
        return getattr(self._python_stepper_context(), "_error", None)

    def _clear_python_stepper_error(self):
        """Drop any stashed exception before a solve."""
        context = self._python_stepper_context()
        if getattr(context, "_error", None) is not None:
            context._error = None

    def adjoint_solve(self):
        r"""Solve the adjoint problem."""
        self._set_problem_eval_funcs(
            self._ctx,
            self._problem,
            self.nullspace,
            self.nullspace_T,
            self.near_nullspace,
        )
        # Make sure appcontext is attached to the DM before the adjoint solve.
        dm = self.ts.getDM()

        with ExitStack() as stack:
            for ctx in chain(
                (
                    self.inserted_options(),
                    dmhooks.add_hooks(dm, self, appctx=self._ctx),
                ),
                self._transfer_operators,
            ):
                stack.enter_context(ctx)
            self.ts.adjointSolve()

        check_ts_convergence(self.ts)

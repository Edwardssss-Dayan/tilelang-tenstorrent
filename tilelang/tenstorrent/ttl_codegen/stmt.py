"""Structured Device statement and control-flow emission."""

from __future__ import annotations

from contextlib import contextmanager

from tvm import tirx


_TRANSIENT_STATE_FACTORIES = {
    "reserved": dict,
    "values": dict,
    "pending_copies": dict,
    "pending_pipe_copies": dict,
    "completed_pipe_transfers": set,
    "assembled": dict,
    "compute_values": dict,
    "loop_states": dict,
    "accumulators": dict,
}


class TTLStatementEmitterMixin:
    def _reset_transient_state(self) -> None:
        for name, factory in _TRANSIENT_STATE_FACTORIES.items():
            setattr(self, name, factory())

    def emit_statement(self, statement) -> None:
        if isinstance(statement, tirx.SeqStmt):
            for child in statement.seq:
                self.emit_statement(child)
            return
        if isinstance(statement, tirx.Bind):
            if isinstance(statement.value, tirx.Call) and str(statement.value.op.name) in {
                "tl.tt.tensor_ref",
                "tl.tt.dfb_stream_ref",
                "tl.tt.pipe_net_ref",
                "tl.tt.accumulator_ref",
                "tl.tt.compute_value_ref",
                "tl.tt.compute_state_ref",
            }:
                return
            raise NotImplementedError(f"TTL statement emitter has no mapping for Device Bind {statement.var.name}")
        if isinstance(statement, tirx.Evaluate):
            if isinstance(statement.value, tirx.IntImm) and int(statement.value) == 0:
                return
            if not isinstance(statement.value, tirx.Call):
                raise NotImplementedError(f"TTL statement emitter requires a Device call, got {statement.value}")
            with self.location(statement.value.span):
                self.emit_call(statement.value)
            return
        if isinstance(statement, tirx.SBlockRealize):
            self.emit_sblock(statement)
            return
        if isinstance(statement, tirx.For):
            self.emit_for(statement)
            return
        if isinstance(statement, tirx.IfThenElse):
            self.emit_if(statement)
            return
        raise NotImplementedError(f"TTL statement emitter has no mapping for {type(statement).__name__}")

    def emit_sblock(self, realize) -> None:
        block = realize.block
        name = str(block.name_hint)
        if name in ("root", "tt_device_core_work"):
            self.emit_statement(block.body)
            return
        if name != "tt_device_stream_work":
            raise NotImplementedError(f"TTL statement emitter has no mapping for SBlock {name!r}")
        role_attr = block.annotations.get("tt.communication_role")
        if role_attr is None:
            self.emit_statement(block.body)
            return
        role = str(role_attr)
        pipe_net_ids = tuple(map(int, block.annotations["tt.pipe_net_ids"]))
        if len(pipe_net_ids) != 1:
            raise NotImplementedError("TTL PipeNet stream regions currently require exactly one static PipeNet")
        pipe_net_id = pipe_net_ids[0]
        try:
            records = self.pipenet_attributes[pipe_net_id]
        except KeyError as error:
            raise RuntimeError(f"Device communication region references missing PipeNet {pipe_net_id}") from error
        if role == "source":
            operation = self.bindings.ttl.pipenet_foreach_src(records)
            pipe_type = self.bindings.ttl.SelectedPipeSrcType.get(self.context)
        elif role == "destination":
            operation = self.bindings.ttl.pipenet_foreach_dst(records)
            pipe_type = self.bindings.ttl.SelectedPipeDstType.get(self.context)
        else:
            raise ValueError(f"invalid Device communication role {role!r}")
        region_block = self.bindings.ir.Block.create_at_start(operation.body, [pipe_type])
        previous_pipe, previous_net = self.selected_pipe, self.selected_pipe_net
        try:
            with self.bindings.ir.InsertionPoint(region_block):
                self.selected_pipe = region_block.arguments[0]
                self.selected_pipe_net = pipe_net_id
                self.emit_statement(block.body)
                self.bindings.ttl.yield_([])
        finally:
            self.selected_pipe, self.selected_pipe_net = previous_pipe, previous_net

    @contextmanager
    def _isolated_transient_state(self):
        """Fork bookkeeping containers, not SSA values; this does not roll back IR."""
        outer = {name: getattr(self, name) for name in _TRANSIENT_STATE_FACTORIES}
        try:
            for name, value in outer.items():
                setattr(self, name, value.copy())
            yield
        finally:
            for name, value in outer.items():
                setattr(self, name, value)

    def emit_if(self, statement) -> None:
        condition = self.scalar.emit(statement.condition)
        operation = self.bindings.scf.IfOp(
            cond=condition,
            results_=[],
            has_else=statement.else_case is not None,
        )
        with self._isolated_transient_state(), self.bindings.ir.InsertionPoint(operation.then_block):
            self.emit_statement(statement.then_case)
            self.bindings.scf.YieldOp([])
        if statement.else_case is not None:
            with self._isolated_transient_state(), self.bindings.ir.InsertionPoint(operation.else_block):
                self.emit_statement(statement.else_case)
                self.bindings.scf.YieldOp([])

    def _loop_carried_bindings(self, body) -> tuple[tuple[str, int], ...]:
        states = set()
        initialized_states = set()
        accumulators = set()
        initialized_accumulators = set()

        def visit(node):
            if not isinstance(node, tirx.Call) or not hasattr(node.op, "name"):
                return
            name = str(node.op.name)
            if name == "tl.tt.compute_value_state_init":
                initialized_states.add(self.resource_id(node.args[0], "tl.tt.compute_state_ref"))
            elif name in (
                "tl.tt.compute_value_state_input",
                "tl.tt.compute_value_state_yield",
            ):
                position = 1 if name.endswith("_input") else 0
                states.add(self.resource_id(node.args[position], "tl.tt.compute_state_ref"))
            elif name == "tl.tt.accumulator_init":
                initialized_accumulators.add(self.resource_id(node.args[0], "tl.tt.accumulator_ref"))
            elif name == "tl.tt.gemm_update":
                accumulators.add(self.resource_id(node.args[2], "tl.tt.accumulator_ref"))

        tirx.stmt_functor.post_order_visit(body, visit)
        # Include outer state updated by nested loops, but not iteration-local initializers.
        return tuple(("loop_states", identifier) for identifier in sorted(states - initialized_states)) + tuple(
            ("accumulators", identifier) for identifier in sorted(accumulators - initialized_accumulators)
        )

    def emit_for(self, statement) -> None:
        lower = self.scalar.emit(statement.min)
        upper = self.bindings.arith.addi(lower, self.scalar.emit(statement.extent))
        step = self.scalar.index_constant(1)
        carried_bindings = self._loop_carried_bindings(statement.body)
        carried = []
        for name, identifier in carried_bindings:
            values = getattr(self, name)
            if identifier not in values:
                kind = "compute loop state" if name == "loop_states" else "accumulator"
                raise RuntimeError(f"{kind} {identifier} has no initializer")
            carried.append(values[identifier])
        state_cbs = []
        # The pinned TT-Lang materializer uses one block although the next
        # state is reserved before the old state is consumed. Own that protocol
        # here so both generations fit and allocation still sees the capacity.
        for value in carried:
            tensor_type = self.bindings.ir.RankedTensorType(value.type)
            cb_type = self.bindings.ttl.CircularBufferType.get(self.context, list(tensor_type.shape), tensor_type.element_type, 2)
            with self.bindings.ir.InsertionPoint.at_block_begin(self.entry_block):
                cb = self.bindings.ttl.bind_cb(cb_type, self.next_state_cb, block_count=2)
                cb.owner.attributes["ttl.compiler_allocated"] = self.bindings.ir.UnitAttr.get(self.context)
            self.next_state_cb += 1
            state_cbs.append(cb)
            reserved = self.bindings.ttl.cb_reserve(value.type, cb)
            self.bindings.ttl.store(value, reserved)
            self.bindings.ttl.cb_push(cb)
        operation = self.bindings.scf.ForOp(lower, upper, step, [])
        previous_scalar = self.scalar_values.get(statement.loop_var)
        outer_values = set(self.values)
        try:
            with self._isolated_transient_state(), self.bindings.ir.InsertionPoint(operation.body):
                self.scalar_values[statement.loop_var] = operation.induction_variable
                for (name, identifier), initial, cb in zip(carried_bindings, carried, state_cbs, strict=True):
                    value = self.bindings.ttl.cb_wait(initial.type, cb)
                    getattr(self, name)[identifier] = self.bindings.ttl.attach_cb(initial.type, value, cb)
                self.emit_statement(statement.body)
                # A retained DFB is a loop-backedge value. Close its wait in
                # this block and republish it; TT-Lang auto-sync otherwise
                # inserts a pop because it cannot pair an outer-scope release.
                for identifier in sorted(self.values.keys() - outer_values):
                    value = self.values[identifier]
                    cb = self.cbs[identifier]
                    if int(self.groups[identifier].block_count) < 2:
                        raise NotImplementedError("loop-carried DFB republishing requires at least two blocks")
                    reserved = self.bindings.ttl.cb_reserve(value.type, cb)
                    self.bindings.ttl.store(value, reserved)
                    self.bindings.ttl.cb_pop(cb)
                    self.bindings.ttl.cb_push(cb)
                for (name, identifier), cb in zip(carried_bindings, state_cbs, strict=True):
                    value = getattr(self, name)[identifier]
                    reserved = self.bindings.ttl.cb_reserve(value.type, cb)
                    self.bindings.ttl.store(value, reserved)
                    self.bindings.ttl.cb_pop(cb)
                    self.bindings.ttl.cb_push(cb)
                self.bindings.scf.YieldOp([])
        finally:
            if previous_scalar is None:
                self.scalar_values.pop(statement.loop_var, None)
            else:
                self.scalar_values[statement.loop_var] = previous_scalar
        for (name, identifier), initial, cb in zip(carried_bindings, carried, state_cbs, strict=True):
            # Also handles zero-trip loops: the initializer remains queued.
            value = self.bindings.ttl.cb_wait(initial.type, cb)
            getattr(self, name)[identifier] = self.bindings.ttl.attach_cb(initial.type, value, cb)


__all__ = ["TTLStatementEmitterMixin"]

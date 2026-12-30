from __future__ import annotations

from typing import Any, Literal
from functools import cached_property
from dataclasses import asdict, dataclass
from collections.abc import Callable, Sequence

from tvm import tir
from tvm.tir.stmt_functor import post_order_visit

from tilelang import tvm
from tilelang.engine.param import KernelParam


RuntimeScalarSourceKind = Literal["shape", "stride"]
SUNMMIO_ABI_METADATA_FILE = "abi.json"


def resolve_dimension(expr: tir.PrimExpr, bindings: dict[str, Any]) -> int:
    """Evaluate a layout or rank-shape expression using the launch scalars."""
    if isinstance(expr, tir.IntImm):
        return int(expr)
    values = {}
    for var in tir.analysis.undefined_vars(expr):
        if var.name not in bindings:
            raise ValueError(f"Cannot resolve Sunmmio dimension {expr}: missing scalar {var.name!r}.")
        values[var] = tir.const(int(bindings[var.name]), var.dtype)
    result = tvm.arith.Analyzer().simplify(tir.stmt_functor.substitute(expr, values))
    if not isinstance(result, tir.IntImm):
        raise ValueError(f"Cannot resolve Sunmmio dimension {expr} to an integer.")
    return int(result)


@dataclass(frozen=True)
class SunmmioDramRequirement:
    """Per-core DRAM footprint in device argument order."""

    index: int
    dtype: str
    # Static kernels store a byte count. Dynamic ones retain the TIR layout
    # operands together so variable identity survives a disk-cache round trip.
    footprint: int | str

    def __post_init__(self) -> None:
        if type(self.footprint) is int and self.footprint > 0:
            return
        # Validate cached TIR once, before accepting the ABI.
        if (
            isinstance(self.footprint, str)
            and self.footprint
            and len(self._operands) % 2 == 1
            and all(isinstance(expr, tir.PrimExpr) for expr in self._operands)
        ):
            return
        raise ValueError(f"Invalid DRAM footprint for device parameter {self.index}.")

    @cached_property
    def _operands(self) -> tuple[tir.PrimExpr, ...]:
        try:
            return tuple(tvm.ir.load_json(self.footprint))
        except (TypeError, ValueError, tvm.error.TVMError) as exc:
            raise ValueError(f"Invalid DRAM layout for device parameter {self.index}.") from exc

    @staticmethod
    def _byte_count(dtype: str, operands: Sequence[int]) -> int:
        # CuteLayout::GetStorageSize, using wide arithmetic even for int32 modes.
        offset, *modes = operands
        extents, strides = modes[::2], modes[1::2]
        if offset < 0 or any(n <= 0 for n in extents) or any(s < 0 for s in strides):
            raise ValueError("Invalid DRAM layout bounds.")
        elements = offset + 1 + sum((n - 1) * s for n, s in zip(extents, strides, strict=True))
        storage = tvm.DataType(dtype)
        return (elements * storage.bits * storage.lanes + 7) // 8

    @classmethod
    def from_buffer(cls, index: int, buffer: tir.Buffer, layout: Any) -> SunmmioDramRequirement:
        shape = tvm.get_global_func("tl.CuteLayout_mode_shape")(layout)
        strides = tvm.get_global_func("tl.CuteLayout_mode_stride")(layout)
        operands = [buffer.elem_offset]
        for extent, stride in zip(shape, strides, strict=True):
            operands.extend((extent, stride))
        dtype = str(buffer.dtype)
        if all(isinstance(expr, tir.IntImm) for expr in operands):
            return cls(index, dtype, cls._byte_count(dtype, [int(expr) for expr in operands]))
        return cls(index, dtype, tvm.ir.save_json(tvm.runtime.convert(operands)))

    def required_bytes(self, bindings: dict[str, Any]) -> int:
        if isinstance(self.footprint, int):
            return self.footprint
        return self._byte_count(self.dtype, [resolve_dimension(expr, bindings) for expr in self._operands])

    def required_peer_bytes(self, rank_bindings: Sequence[dict[str, Any]], name: str) -> int:
        """Check peer addressing and return the largest per-core span."""
        if isinstance(self.footprint, int):
            return self.footprint
        required = 0
        reference = None
        for rank, bindings in enumerate(rank_bindings):
            operands = tuple(resolve_dimension(expr, bindings) for expr in self._operands)
            required = max(required, self._byte_count(self.dtype, operands))
            # Only the outermost extent of each CuteLayout dimension can
            # vary. Inner radices are constant in this kernel, so the origin
            # and mode strides determine the address of every common index.
            mapping = operands[::2]
            if reference is None:
                reference = mapping
            elif mapping != reference:
                raise ValueError(
                    f"Sunmmio rank {rank} remote-writable DRAM argument {name!r} has an incompatible device layout. "
                    f"Expected element offset and mode strides {reference} from rank 0, got {mapping}."
                )
        return required


@dataclass(frozen=True)
class SunmmioRuntimeScalar:
    """One hidden scalar argument in the lowered Sunmmio kernel ABI."""

    name: str
    source_param_index: int | None = None
    source_kind: RuntimeScalarSourceKind | None = None
    source_dim: int | None = None

    def __post_init__(self) -> None:
        source = (self.source_param_index, self.source_kind, self.source_dim)
        if any(field is not None for field in source) and not all(field is not None for field in source):
            raise ValueError(
                f"Sunmmio runtime scalar {self.name!r} has a partial source binding {source}; set all three source fields or none."
            )

    @property
    def is_bound(self) -> bool:
        return self.source_param_index is not None and self.source_kind is not None and self.source_dim is not None


@dataclass(frozen=True)
class SunmmioKernelABI:
    """Runtime-agnostic Sunmmio kernel ABI metadata.

    ABI describes the public JIT parameters, the device kernel argument order, and hidden scalar
    arguments required by the lowered device kernel.
    """

    kernel_name: str
    public_arg_count: int
    public_param_names: tuple[str, ...]
    device_param_names: tuple[str, ...]
    device_param_dtypes: tuple[str, ...]
    runtime_scalars: tuple[SunmmioRuntimeScalar, ...]

    # Legacy caches have no public type metadata and require all public slots.
    public_param_dtypes: tuple[str, ...] = ()
    rank_id_index: int | None = None
    requires_sucomm: bool = False
    peer_writable_dram: tuple[SunmmioDramRequirement, ...] = ()
    dram_memory_signal_count: int = 0
    local_dram: tuple[SunmmioDramRequirement, ...] = ()
    dist_mode: Literal["direct", "proxy"] = "direct"

    @property
    def requires_proxy(self) -> bool:
        return self.requires_sucomm and self.dist_mode == "proxy"

    def __post_init__(self) -> None:
        if self.dist_mode not in ("direct", "proxy"):
            raise ValueError(f"Invalid Sunmmio dist mode {self.dist_mode!r}.")
        count = self.dram_memory_signal_count
        if type(count) is not int or count < 0 or (count and not self.requires_sucomm):
            raise ValueError(f"Invalid Sunmmio DRAM signal count {count!r} for requires_sucomm={self.requires_sucomm}.")
        if len(self.public_param_names) != self.public_arg_count:
            raise ValueError(
                f"Sunmmio ABI has {len(self.public_param_names)} public param names but public_arg_count={self.public_arg_count}."
            )
        scalar_names = self.runtime_scalar_names
        for group, names in (("public", self.public_param_names), ("scalar", scalar_names)):
            if len(set(names)) != len(names):
                raise ValueError(f"Sunmmio ABI has duplicate {group} param names: {names}.")
        overlap = set(self.public_param_names) & set(scalar_names)
        if overlap:
            raise ValueError(f"Sunmmio ABI public and scalar names collide: {sorted(overlap)}.")
        known = set(self.public_param_names) | set(scalar_names)
        required = set(known)
        if self.public_param_dtypes:
            if len(self.public_param_dtypes) != self.public_arg_count:
                raise ValueError("Sunmmio ABI public dtype count does not match public signature")
            required = set(scalar_names) | {
                name for name, dtype in zip(self.public_param_names, self.public_param_dtypes) if dtype == "handle"
            }
        if self.rank_id_index is not None:
            if not 0 <= self.rank_id_index < self.public_arg_count:
                raise ValueError("Invalid Sunmmio RankId parameter index")
            required.add(self.public_param_names[self.rank_id_index])
        device = set(self.device_param_names)
        if len(device) != len(self.device_param_names) or not required <= device <= known:
            raise ValueError(
                f"Sunmmio device param names {self.device_param_names} are not a permutation of "
                f"public + scalar names {tuple(sorted(known))}."
            )
        if len(self.device_param_dtypes) != len(self.device_param_names):
            raise ValueError(
                f"Sunmmio ABI has {len(self.device_param_dtypes)} device param dtypes but {len(self.device_param_names)} device params."
            )

        for target in (*self.peer_writable_dram, *self.local_dram):
            index = target.index
            if type(index) is not int or not 0 <= index < len(self.device_param_dtypes) or self.device_param_dtypes[index] != "handle":
                raise ValueError(f"Invalid DRAM device parameter index: {index!r}.")

        types = dict(zip(self.public_param_names, self.public_param_dtypes))
        for name, dtype in zip(self.device_param_names, self.device_param_dtypes):
            if name in types and types[name] != dtype:
                raise ValueError(f"Sunmmio device dtype for {name} differs from its public dtype")
            if name in scalar_names and dtype == "handle":
                raise ValueError(f"Sunmmio hidden scalar {name} cannot be a handle")
        for scalar in self.runtime_scalars:
            if scalar.is_bound and (
                not 0 <= scalar.source_param_index < self.public_arg_count
                or scalar.source_dim < 0
                or scalar.source_kind not in ("shape", "stride")
                or (self.public_param_dtypes and self.public_param_dtypes[scalar.source_param_index] != "handle")
            ):
                raise ValueError(f"Invalid public tensor binding for Sunmmio hidden scalar {scalar.name}")

    @classmethod
    def from_modules(
        cls,
        func_or_mod: tir.PrimFunc | tvm.IRModule,
        host_mod: tvm.IRModule | None,
        device_mod: tvm.IRModule | None,
        params: Sequence[KernelParam],
    ) -> SunmmioKernelABI:
        """Build ABI metadata from lowered modules using strict source ownership.

        Source ownership:
        - public signature comes from the original PrimFunc;
        - device symbol, argument order, and dtypes come from device_mod;
        - hidden scalar expressions come from the host call into the device kernel;
        - shape/stride symbol bindings come from tensor metadata or public buffers.
        """

        prim_func = _require_primary_prim_func(func_or_mod)
        public_signature = _read_public_signature(prim_func, params)
        device_signature = _read_device_signature(device_mod)

        rank_index = (
            int(prim_func.attrs["tl.dist.rank_id_param_index"])
            if prim_func.attrs and "tl.dist.rank_id_param_index" in prim_func.attrs
            else None
        )
        if rank_index is not None:
            device_rank = device_signature.rank_id_index
            if (
                not 0 <= rank_index < public_signature.arg_count
                or device_rank is None
                or not 0 <= device_rank < len(device_signature.param_names)
                or public_signature.param_names[rank_index] != device_signature.param_names[device_rank]
            ):
                raise ValueError("Sunmmio RankId differs between public and device signatures")
        public_name_set = set(public_signature.param_names)
        runtime_scalar_names = tuple(name for name in device_signature.param_names if name not in public_name_set)
        host_launch = None
        if runtime_scalar_names:
            host_launch = _read_host_launch(host_mod, device_signature.kernel_name, len(device_signature.param_names))
            for i, name in enumerate(device_signature.param_names):
                if name in runtime_scalar_names and str(host_launch.arg_exprs[i].dtype) != device_signature.param_dtypes[i]:
                    raise ValueError(f"Sunmmio hidden scalar {name} differs in host and device dtype")

        symbol_sources = _read_symbol_sources(prim_func, public_signature.param_names)
        runtime_scalars = _build_runtime_scalars(runtime_scalar_names, device_signature.param_names, host_launch, symbol_sources)

        return cls(
            kernel_name=device_signature.kernel_name,
            public_arg_count=public_signature.arg_count,
            public_param_names=public_signature.param_names,
            public_param_dtypes=tuple(str(param.dtype) for param in prim_func.params[: public_signature.arg_count]),
            rank_id_index=rank_index,
            requires_sucomm=device_signature.requires_sucomm,
            dist_mode=device_signature.dist_mode,
            dram_memory_signal_count=device_signature.dram_memory_signal_count,
            peer_writable_dram=device_signature.peer_writable_dram,
            local_dram=device_signature.local_dram,
            device_param_names=device_signature.param_names,
            runtime_scalars=tuple(runtime_scalars),
            device_param_dtypes=device_signature.param_dtypes,
        )

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> SunmmioKernelABI:
        required = {
            "kernel_name",
            "public_arg_count",
            "public_param_names",
            "device_param_names",
            "device_param_dtypes",
            "runtime_scalars",
        }
        if data.get("requires_sucomm", False):
            # The count also determines whether the ELF takes a trailing pool pointer.
            required.update(("peer_writable_dram", "dram_memory_signal_count"))
        if data.get("rank_id_index") is not None:
            # Older caches lack per-core layout information for local tensors.
            required.add("local_dram")
        missing = sorted(required - set(data))
        if missing:
            raise ValueError(f"Sunmmio ABI metadata is missing required field(s): {', '.join(missing)}.")

        runtime_scalars = tuple(
            SunmmioRuntimeScalar(
                name=str(scalar["name"]),
                source_param_index=scalar.get("source_param_index"),
                source_kind=scalar.get("source_kind"),
                source_dim=scalar.get("source_dim"),
            )
            for scalar in data["runtime_scalars"]
        )
        return cls(
            kernel_name=str(data["kernel_name"]),
            public_arg_count=int(data["public_arg_count"]),
            public_param_names=tuple(str(name) for name in data["public_param_names"]),
            public_param_dtypes=tuple(str(t) for t in data.get("public_param_dtypes", ())),
            rank_id_index=data.get("rank_id_index"),
            requires_sucomm=data.get("requires_sucomm", False),
            dist_mode=data.get("dist_mode", "direct"),
            dram_memory_signal_count=data.get("dram_memory_signal_count", 0),
            peer_writable_dram=tuple(SunmmioDramRequirement(**item) for item in data.get("peer_writable_dram", ())),
            local_dram=tuple(SunmmioDramRequirement(**item) for item in data.get("local_dram", ())),
            device_param_names=tuple(str(name) for name in data["device_param_names"]),
            runtime_scalars=runtime_scalars,
            device_param_dtypes=tuple(str(dtype) for dtype in data["device_param_dtypes"]),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "public_arg_count": self.public_arg_count,
            "public_param_names": list(self.public_param_names),
            "public_param_dtypes": list(self.public_param_dtypes),
            "rank_id_index": self.rank_id_index,
            "requires_sucomm": self.requires_sucomm,
            "dist_mode": self.dist_mode,
            "dram_memory_signal_count": self.dram_memory_signal_count,
            "peer_writable_dram": [asdict(item) for item in self.peer_writable_dram],
            "local_dram": [asdict(item) for item in self.local_dram],
            "device_param_names": list(self.device_param_names),
            "device_param_dtypes": list(self.device_param_dtypes),
            "runtime_scalars": [
                {
                    "name": scalar.name,
                    "source_param_index": scalar.source_param_index,
                    "source_kind": scalar.source_kind,
                    "source_dim": scalar.source_dim,
                }
                for scalar in self.runtime_scalars
            ],
        }

    @property
    def peer_writable_dram_indices(self) -> tuple[int, ...]:
        return tuple(target.index for target in self.peer_writable_dram)

    @property
    def runtime_scalar_names(self) -> tuple[str, ...]:
        return tuple(scalar.name for scalar in self.runtime_scalars)

    @property
    def runtime_scalar_count(self) -> int:
        return len(self.runtime_scalars)

    @property
    def full_arg_count(self) -> int:
        return self.public_arg_count + self.runtime_scalar_count

    def materialize_runtime_args(
        self,
        args: Sequence[Any],
        resolve_binding: Callable[[Any, RuntimeScalarSourceKind, int], int],
    ) -> list[Any]:
        """Return runtime arguments in device ABI order."""

        if self.runtime_scalar_count and len(args) == self.full_arg_count:
            public_values = args[: self.public_arg_count]
            explicit_scalar_values = args[self.public_arg_count :]
        elif len(args) == self.public_arg_count:
            public_values = args
            explicit_scalar_values = None
        else:
            if self.runtime_scalar_count:
                raise ValueError(
                    f"Sunmmio kernel expected {self.public_arg_count} public arguments "
                    f"or {self.full_arg_count} public arguments plus explicit scalar ABI arguments, got {len(args)}"
                )
            raise ValueError(f"Sunmmio kernel expected {self.public_arg_count} arguments, got {len(args)}")

        scalar_values: dict[str, Any] = {}
        if explicit_scalar_values is not None:
            scalar_values = dict(zip(self.runtime_scalar_names, explicit_scalar_values))
        else:
            missing = [scalar.name for scalar in self.runtime_scalars if not scalar.is_bound]
            if missing:
                missing_names = ", ".join(missing)
                raise ValueError(
                    "Sunmmio kernel has hidden scalar ABI arguments that cannot be inferred "
                    f"from tensor shape/stride metadata: {missing_names}. Pass explicit scalar ABI arguments after the public arguments."
                )
            for scalar in self.runtime_scalars:
                assert scalar.source_param_index is not None
                assert scalar.source_kind is not None
                assert scalar.source_dim is not None
                source_arg = public_values[scalar.source_param_index]
                scalar_values[scalar.name] = resolve_binding(source_arg, scalar.source_kind, scalar.source_dim)

        public_args = _build_public_arg_map(self.public_param_names, public_values)
        runtime_args = []
        for name in self.device_param_names:
            if name in public_args:
                runtime_args.append(public_args[name])
            elif name in scalar_values:
                runtime_args.append(scalar_values[name])
            else:
                raise ValueError(f"Cannot materialize Sunmmio device ABI argument {name!r}.")
        return runtime_args


@dataclass(frozen=True)
class _PublicSignature:
    arg_count: int
    param_names: tuple[str, ...]


@dataclass(frozen=True)
class _DeviceSignature:
    kernel_name: str
    param_names: tuple[str, ...]
    param_dtypes: tuple[str, ...]
    rank_id_index: int | None
    requires_sucomm: bool
    dist_mode: str
    dram_memory_signal_count: int
    peer_writable_dram: tuple[SunmmioDramRequirement, ...]
    local_dram: tuple[SunmmioDramRequirement, ...]


@dataclass(frozen=True)
class _HostLaunch:
    kernel_name: str
    arg_exprs: tuple[Any, ...]


def _require_primary_prim_func(func_or_mod: tir.PrimFunc | tvm.IRModule) -> tir.PrimFunc:
    if isinstance(func_or_mod, tir.PrimFunc):
        return func_or_mod

    funcs = [func for _, func in func_or_mod.functions.items() if isinstance(func, tir.PrimFunc)]
    if len(funcs) != 1:
        raise ValueError(f"Sunmmio ABI requires exactly one public PrimFunc, got {len(funcs)}.")
    return funcs[0]


def _read_public_signature(func: tir.PrimFunc, params: Sequence[KernelParam]) -> _PublicSignature:
    arg_count = len(params)
    if len(func.params) < arg_count:
        raise ValueError(f"Sunmmio public PrimFunc has {len(func.params)} params but expected at least {arg_count}.")

    names = []
    for index, param in enumerate(func.params[:arg_count]):
        if param in func.buffer_map:
            names.append(func.buffer_map[param].data.name)
        elif isinstance(param, tir.Var):
            names.append(param.name)
        else:
            raise ValueError(f"Unsupported Sunmmio public ABI param at index {index}: {param!r}.")
    return _PublicSignature(arg_count=arg_count, param_names=tuple(names))


def _read_device_signature(mod: tvm.IRModule | None) -> _DeviceSignature:
    if mod is None:
        raise ValueError("Sunmmio ABI extraction requires device_mod.")

    candidates: list[tuple[str, tir.PrimFunc]] = []
    for global_var, func in mod.functions.items():
        if not isinstance(func, tir.PrimFunc):
            continue
        attrs = func.attrs
        if attrs and attrs.get("tir.is_global_func", False):
            candidates.append((global_var.name_hint, func))

    if len(candidates) != 1:
        raise ValueError(f"Sunmmio ABI extraction requires exactly one device kernel, got {len(candidates)}.")

    kernel_name, device_func = candidates[0]
    param_names = []
    param_dtypes = []
    for index, param in enumerate(device_func.params):
        if not isinstance(param, tir.Var):
            raise ValueError(f"Unsupported Sunmmio device ABI param at index {index}: {param!r}.")
        param_names.append(param.name)
        param_dtypes.append(str(param.dtype))
    counts = device_func.attrs.get("tl.dist.signal_counts", {}) if device_func.attrs else {}
    requires_sucomm = any(int(count) > 0 for count in counts.values())
    rank_index = int(device_func.attrs["tl.dist.rank_id_param_index"]) if "tl.dist.rank_id_param_index" in device_func.attrs else None
    peer = _read_peer_writable_dram(device_func) if requires_sucomm else ()
    local = ()
    if rank_index is not None:
        # Use the lowered per-core layout including any physical padding.
        # A peer destination is checked separately against all senders.
        param_indices = {param: index for index, param in enumerate(device_func.params)}
        remote_indices = {target.index for target in peer}
        local = tuple(
            sorted(
                (
                    SunmmioDramRequirement.from_buffer(param_indices[buffer.data], buffer, layout)
                    for buffer, layout in device_func.attrs.get("global_layout_map", {}).items()
                    if buffer.data in param_indices and param_indices[buffer.data] not in remote_indices
                ),
                key=lambda target: target.index,
            )
        )
    return _DeviceSignature(
        requires_sucomm=requires_sucomm,
        dist_mode=str(device_func.attrs.get("tl.sunmmio_dist_mode", "direct")),
        dram_memory_signal_count=int(counts.get("dram_memory", 0)),
        peer_writable_dram=peer,
        local_dram=local,
        kernel_name=kernel_name,
        param_names=tuple(param_names),
        param_dtypes=tuple(param_dtypes),
        rank_id_index=rank_index,
    )


def _read_peer_writable_dram(func: tir.PrimFunc) -> tuple[SunmmioDramRequirement, ...]:
    """Find device parameters used as DRAM destinations of lowered inter-rank puts."""
    dist_put = tvm.ir.Op.get("tl.dist_put_")
    region = tvm.ir.Op.get("tl.tileop.region")
    param_indices = {param: index for index, param in enumerate(func.params)}
    layouts = func.attrs.get("global_layout_map", {})
    destinations = {}

    def visit(node: Any) -> None:
        if not isinstance(node, tir.Call) or not node.op.same_as(dist_put):
            return
        destination = node.args[1]
        if isinstance(destination, tir.Call) and destination.op.same_as(region):
            destination = destination.args[0]
        if not isinstance(destination, (tir.BufferLoad, tir.BufferRegion)):
            raise ValueError(f"Unsupported Sunmmio inter-rank put destination: {destination}.")
        buffer = destination.buffer
        if buffer.scope() in ("", "global") and buffer.data in param_indices:
            if buffer not in layouts:
                raise ValueError(f"Missing per-core layout for remote-writable DRAM argument {buffer.name!r}.")
            index = param_indices[buffer.data]
            if buffer not in destinations:
                destinations[buffer] = SunmmioDramRequirement.from_buffer(index, buffer, layouts[buffer])

    post_order_visit(func.body, visit)
    return tuple(sorted(destinations.values(), key=lambda item: item.index))


def _read_host_launch(host_mod: tvm.IRModule | None, kernel_name: str, expected_arg_count: int) -> _HostLaunch:
    if host_mod is None:
        raise ValueError(f"Sunmmio ABI extraction requires host_mod to bind hidden scalar args for {kernel_name!r}.")

    calls: list[_HostLaunch] = []
    for _, func in host_mod.functions.items():
        if not isinstance(func, tir.PrimFunc):
            continue

        def visitor(node):
            if not isinstance(node, tir.Call):
                return
            if _call_op_name(node) not in {"tir.call_extern", "tir.call_packed", "tir.tvm_call_packed"}:
                return
            if not node.args:
                return
            name = _string_value(node.args[0])
            if name == kernel_name:
                calls.append(_HostLaunch(kernel_name=name, arg_exprs=tuple(node.args[1:])))

        post_order_visit(func.body, visitor)

    if len(calls) != 1:
        raise ValueError(f"Sunmmio ABI extraction expected one host launch for {kernel_name!r}, got {len(calls)}.")
    host_launch = calls[0]
    if len(host_launch.arg_exprs) < expected_arg_count:
        raise ValueError(
            f"Sunmmio host launch for {kernel_name!r} has {len(host_launch.arg_exprs)} args, expected at least {expected_arg_count}."
        )
    return host_launch


def _read_symbol_sources(
    func: tir.PrimFunc,
    public_param_names: Sequence[str],
) -> dict[str, tuple[int, RuntimeScalarSourceKind, int]]:
    symbol_sources: dict[str, tuple[int, RuntimeScalarSourceKind, int]] = {}
    # Match MakePackedAPI: MeshTensor callers supply a rank-local tensor.
    # A global or core-local view could bind m to ceildiv(m, world_size).
    tensor_meta = func.attrs.get("tensor_meta", {}) if func.attrs else {}
    for index, name in enumerate(public_param_names):
        param = func.params[index]
        if name in tensor_meta:
            meta = tensor_meta[name]
            shape = meta.get("rank_shape", meta.get("global_shape", ()))
            strides = meta.get("rank_strides", meta.get("global_strides", ()))
        elif param in func.buffer_map:
            buffer = func.buffer_map[param]
            shape, strides = buffer.shape, buffer.strides
        else:
            continue
        for dim, expr in enumerate(shape):
            if isinstance(expr, tir.Var) and (expr.name not in symbol_sources or symbol_sources[expr.name][1] == "stride"):
                symbol_sources[expr.name] = (index, "shape", dim)
        for dim, expr in enumerate(strides if strides is not None else ()):
            if isinstance(expr, tir.Var):
                symbol_sources.setdefault(expr.name, (index, "stride", dim))
    return symbol_sources


def _build_runtime_scalars(
    runtime_scalar_names: Sequence[str],
    device_param_names: Sequence[str],
    host_launch: _HostLaunch | None,
    symbol_sources: dict[str, tuple[int, RuntimeScalarSourceKind, int]],
) -> list[SunmmioRuntimeScalar]:
    scalars = []
    for scalar_name in runtime_scalar_names:
        if host_launch is None:
            raise ValueError(f"Sunmmio hidden scalar {scalar_name!r} requires a host launch expression.")
        device_index = device_param_names.index(scalar_name)
        expr = host_launch.arg_exprs[device_index]
        source = _lookup_symbol_source(expr, symbol_sources)
        if source is None:
            scalars.append(SunmmioRuntimeScalar(name=scalar_name))
            continue
        tensor_index, source_kind, dim_index = source
        scalars.append(
            SunmmioRuntimeScalar(
                name=scalar_name,
                source_param_index=tensor_index,
                source_kind=source_kind,
                source_dim=dim_index,
            )
        )
    return scalars


def _lookup_symbol_source(
    expr: Any,
    symbol_sources: dict[str, tuple[int, RuntimeScalarSourceKind, int]],
) -> tuple[int, RuntimeScalarSourceKind, int] | None:
    var = _identity_var(expr)
    if var is None:
        return None
    return symbol_sources.get(var.name)


def _identity_var(expr: Any) -> tir.Var | None:
    if isinstance(expr, tir.Var):
        return expr
    if isinstance(expr, tir.Cast):
        return _identity_var(expr.value)
    return None


def _call_op_name(call: tir.Call) -> str:
    op = call.op
    name = getattr(op, "name", None)
    if name is not None:
        return str(name)
    return str(op)


def _string_value(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, tir.StringImm):
        return str(value.value)
    raw_value = getattr(value, "value", None)
    if isinstance(raw_value, str):
        return raw_value
    return None


def _build_public_arg_map(public_param_names: Sequence[str], args: Sequence[Any]) -> dict[str, Any]:
    public_args: dict[str, Any] = {}
    for index, name in enumerate(public_param_names):
        if name in public_args:
            raise ValueError(f"Duplicate Sunmmio public ABI argument name {name!r}.")
        public_args[name] = args[index]
    return public_args

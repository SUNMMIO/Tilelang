from __future__ import annotations

import math
import operator
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable
from collections.abc import Sequence

import numpy as np
from tvm import tir
from tvm.target import Target

from tilelang import tvm
from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.base import BaseKernelAdapter
from tilelang.utils.target import determine_target, target_is_sunmmio

from .abi import RuntimeScalarSourceKind, SunmmioKernelABI, _require_primary_prim_func, resolve_dimension
from .libgen import (
    SUNMMIO_PROXY_ENTRY,
    SunmmioKernelArtifact,
    SunmmioLibraryGenerator,
    SunmmioSuDeckLibraryGenerator,
    SunmmioSunsimLibraryGenerator,
)
from .sunsim_symmetric_memory import SunsimSymmetricMemory


class SunmmioKernelAdapter(BaseKernelAdapter):
    """Shared adapter base for Sunmmio runtime backends."""

    def __init__(
        self,
        params: list[KernelParam],
        result_idx: list[int] | int,
        target: str | Target,
        func_or_mod: tir.PrimFunc | tvm.IRModule,
        host_mod: tvm.IRModule | None = None,
        device_mod: tvm.IRModule | None = None,
        device_kernel_source: str | None = None,
        verbose: bool = False,
        kernel_lib_path: str | os.PathLike[str] | None = None,
        abi: SunmmioKernelABI | None = None,
    ):
        self.params = params
        self.result_idx = self._legalize_result_idx(result_idx)
        self.target = Target.canon_target(determine_target(target))
        if not target_is_sunmmio(self.target):
            raise ValueError(f"SunmmioKernelAdapter requires a Sunmmio target, got {self.target}")

        if isinstance(func_or_mod, tir.PrimFunc):
            self.ir_module = tvm.IRModule({func_or_mod.attrs["global_symbol"]: func_or_mod})
        else:
            self.ir_module = func_or_mod

        self.abi = abi or SunmmioKernelABI.from_modules(
            func_or_mod=self.ir_module,
            host_mod=host_mod,
            device_mod=device_mod,
            params=params,
        )
        self.host_mod = host_mod
        self.device_mod = device_mod
        self.device_kernel_source = device_kernel_source or ""
        self.verbose = verbose

        self.lib_generator = self._make_lib_generator(verbose)
        self.lib_generator.update_device_tir_source(self._format_device_mod_tir(device_mod))
        self.lib_generator.update_mlir_source(self.device_kernel_source)
        if kernel_lib_path is None:
            self.lib_generator.compile_lib()
            self.lib_generator.load_lib()
        else:
            self.lib_generator.load_lib(kernel_lib_path)
        self._post_init()

    @classmethod
    def from_database(
        cls,
        params: list[KernelParam],
        result_idx: list[int] | int,
        target: str | Target,
        func_or_mod: tir.PrimFunc | tvm.IRModule,
        host_kernel_source: str | None,
        device_kernel_source: str | None,
        kernel_lib_path: str | None = None,
        verbose: bool = False,
        abi: SunmmioKernelABI | None = None,
    ):
        if kernel_lib_path is None or not os.path.exists(kernel_lib_path):
            raise FileNotFoundError(f"Cached Sunmmio kernel artifact does not exist: {kernel_lib_path}")

        return cls(
            params=params,
            result_idx=result_idx,
            target=target,
            func_or_mod=func_or_mod,
            host_mod=None,
            device_mod=None,
            device_kernel_source=device_kernel_source,
            verbose=verbose,
            kernel_lib_path=kernel_lib_path,
            abi=abi,
        )

    def _convert_torch_func(self) -> Callable[..., Any]:
        def func(*args: Any, **kwargs: Any):
            raise RuntimeError(
                "Sunmmio JIT runtime execution is not implemented yet. Use get_kernel_source() to inspect the generated SUVM MLIR."
            )

        return func

    def _make_lib_generator(self, verbose: bool) -> SunmmioLibraryGenerator:
        return SunmmioLibraryGenerator(self.target, verbose)

    @staticmethod
    def _format_device_mod_tir(device_mod: tvm.IRModule | None) -> str:
        if device_mod is None:
            return ""
        try:
            return device_mod.script()
        except Exception:
            return str(device_mod)

    @property
    def kernel_name(self) -> str:
        return self.abi.kernel_name

    def _validate_abi_arg_count(self, args: Sequence[Any]) -> None:
        expected_public_args = self.abi.public_arg_count
        expected_full_args = self.abi.full_arg_count
        if len(args) in (expected_public_args, expected_full_args):
            return

        if self.abi.runtime_scalar_count:
            raise ValueError(
                f"Sunmmio kernel expected {expected_public_args} public arguments "
                f"or {expected_full_args} public arguments plus explicit scalar ABI arguments, got {len(args)}"
            )
        raise ValueError(f"Sunmmio kernel expected {expected_public_args} arguments, got {len(args)}")

    @property
    def _world_size(self) -> int:
        attrs = _require_primary_prim_func(self.ir_module).attrs
        return int(attrs.get("tl.dist.world_size", 1)) if attrs else 1

    def _prepare_explicit_args(self, args: Sequence[Any]) -> Sequence[Any]:
        self._validate_abi_arg_count(args)
        # Kernels that use RankId without SuComm can be launched directly.
        # Enforce the range used by lowering before reordering public slots.
        index = self.abi.rank_id_index
        if index is None:
            return args
        world_size = self._world_size
        value = args[index]
        if isinstance(value, bool):
            raise TypeError("Sunmmio RankId must be an integer, got bool.")
        try:
            rank = operator.index(value)
        except TypeError as exc:
            raise TypeError(f"Sunmmio RankId must be an integer, got {type(value).__name__}.") from exc
        if not 0 <= rank < world_size:
            raise ValueError(f"Sunmmio RankId must be in [0, {world_size}), got {rank}.")
        return (*args[:index], rank, *args[index + 1 :])

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        return self.device_kernel_source

    def get_host_source(self) -> str:
        if self.host_mod is None:
            return ""
        return self.host_mod.script()


class SunmmioKernelSuDeckAdapter(SunmmioKernelAdapter):
    """Adapter for the real Sunmmio runtime path backed by SuDeck."""

    def _make_lib_generator(self, verbose: bool) -> SunmmioSuDeckLibraryGenerator:
        if self.abi.requires_sucomm:
            raise NotImplementedError("Sunmmio inter-rank launches currently require the sunmmio_sunsim backend.")
        lib_generator = SunmmioSuDeckLibraryGenerator(self.target, self.kernel_name, verbose)
        lib_generator.update_launcher_specs(self._build_launcher_specs())
        return lib_generator

    def _build_launcher_specs(self) -> list[tuple[str, str]]:
        """Launcher specs in device-ABI order: "tensor" for handles, else the scalar dtype."""
        return [
            (name, "tensor" if dtype == "handle" else dtype)
            for name, dtype in zip(self.abi.device_param_names, self.abi.device_param_dtypes)
        ]

    def _resolve_binding(self, source: Any, source_kind: RuntimeScalarSourceKind, dim_index: int) -> int:
        if source_kind == "shape":
            return int(source.shape[dim_index])
        return int(source.stride()[dim_index])

    def _convert_torch_func(self) -> Callable[..., Any]:
        if self.result_idx:
            raise NotImplementedError(
                "sunmmio SuDeck execution requires explicit output tensors; do not pass out_idx. "
                "Allocate outputs as torch_sunmmio device tensors and pass them at the call site."
            )

        def func(*args: Any, **kwargs: Any):
            import torch
            import torch_sunmmio  # noqa: F401 - registers torch.sunmmio
            from torch_sunmmio.sunmmio import unsafe_get_sutensor_handle

            pymodule = self.lib_generator.pymodule
            if pymodule is None:
                raise RuntimeError("Sunmmio SuDeck launch module was not built; compile the kernel before calling it.")
            args = self._prepare_explicit_args(args)
            runtime_args = self.abi.materialize_runtime_args(args, self._resolve_binding)
            call_args = []
            for dtype, value in zip(self.abi.device_param_dtypes, runtime_args):
                if dtype == "handle":
                    call_args.append(unsafe_get_sutensor_handle(value))
                elif dtype.startswith(("float", "bfloat")):
                    call_args.append(float(value))
                else:
                    call_args.append(int(value))
            stream = torch.sunmmio.current_stream()
            stream_handle = torch.sunmmio.unsafe_get_sudeck_stream_handle(stream)
            pymodule.call(*call_args, stream_handle)

        return func


class SunmmioSunsimKernelAdapter(SunmmioKernelAdapter):
    """Runtime adapter for executing Sunmmio kernels through sunsim.

    This adapter intentionally accepts native sunsim markers instead of wrapping
    NumPy arrays implicitly. Outputs must be passed explicitly; out_idx-based
    auto-allocation is reserved for a later runtime TensorSpec path.

    For multi-chip execution, call the compiled kernel with ``group=`` and
    ``rank_args=``. The compiled ``world_size`` must match the number of chips
    in the group. Tuple ``rank_args[r]`` goes to ``group[r]`` and the adapter inserts
    ``r`` at the parameter annotated with ``T.dist.RankId``. Supply the other
    arguments in signature order. Declare peer-writable DRAM tensors together
    with ``SymmetricMemory.create`` and use ``group[r].global_tensor`` for
    ordinary tensors. Read each output's ``result`` after the group runs.
    """

    def _make_lib_generator(self, verbose: bool) -> SunmmioSunsimLibraryGenerator:
        return SunmmioSunsimLibraryGenerator(
            self.target, self.kernel_name, verbose, requires_sucomm=self.abi.requires_sucomm, requires_proxy=self.abi.requires_proxy
        )

    def _convert_torch_func(self) -> Callable[..., Any]:
        if self.result_idx:
            raise NotImplementedError(
                "sunmmio_sunsim requires explicit output arguments. "
                "Do not pass out_idx; use sunsim.Output or sunsim.Inout at the call site."
            )

        def func(*args: Any, group: Any = None, rank_args: Sequence[Sequence[Any]] | None = None, **kwargs: Any):
            sunsim = self._import_sunsim()
            artifact = self.lib_generator.artifact
            if artifact is None:
                raise RuntimeError(
                    "Sunmmio sunsim adapter was created without a materialized ELF artifact. "
                    "Materialize the artifact through SunmmioSunsimLibraryGenerator before constructing the adapter."
                )
            if group is not None or rank_args is not None:
                if args or group is None or rank_args is None:
                    raise ValueError("Pass both group and rank_args without positional kernel arguments for a multi-chip launch.")
                return self._run_group(sunsim, artifact, group, rank_args, **kwargs)

            if self.abi.requires_sucomm:
                raise ValueError("Pass group and rank_args to launch a Sunmmio inter-rank kernel.")
            runtime_args = self._prepare_sunsim_args(args, sunsim)
            kwargs.setdefault("kernel_name", artifact.runtime_kernel_name)
            return sunsim.run(elf=artifact.elf_path, args=runtime_args, **kwargs)

        return func

    def _run_group(
        self,
        sunsim: Any,
        artifact: SunmmioKernelArtifact,
        group: Any,
        rank_args: Sequence[Sequence[Any]],
        *,
        timeout: float = 600.0,
        working_dir: str | os.PathLike[str] | None = None,
    ) -> Any:
        if not hasattr(sunsim, "CommGroup"):
            raise RuntimeError("Multi-chip Sunmmio execution requires a sunsim version with CommGroup support.")
        if not isinstance(group, sunsim.CommGroup):
            raise TypeError("Multi-chip Sunmmio execution requires a sunsim.CommGroup.")

        rank_index = self.abi.rank_id_index
        world_size = self._world_size
        if world_size < 2 or rank_index is None:
            raise ValueError("A multi-chip kernel must be compiled with world_size > 1 and a T.dist.RankId parameter.")
        if len(group) != world_size or len(rank_args) != world_size:
            raise ValueError(
                f"Kernel world_size={world_size} requires {world_size} chips and argument tuples, "
                f"got {len(group)} chips and {len(rank_args)} tuples."
            )
        mesh_features = {str(feature) for feature in self.target.attrs.get("mattr", ())}
        if not {"device_mesh_nrow_4", "device_mesh_ncol_4"} <= mesh_features:
            raise ValueError("Sunmmio CommGroup requires a 4x4 mesh on each chip.")

        if self.abi.requires_proxy:
            if not artifact.proxy_elf_path.is_file():
                raise FileNotFoundError(f"Missing SuComm CCU kernel at {artifact.proxy_elf_path}.")
            if not isinstance(getattr(group, "_compute_launches", None), dict) or not isinstance(
                getattr(group, "_comm_launches", None), dict
            ):
                raise RuntimeError("SuComm Proxy requires SunSim compute and communication launch tables.")
            for rank in range(world_size):
                for role in ("compute", "comm"):
                    scope = getattr(group[rank], role, None)
                    if not callable(getattr(scope, "launch", None)):
                        raise RuntimeError(f"SuComm Proxy requires SunSim group[{rank}].{role}.launch().")

        workdir = Path(working_dir) if working_dir is not None else None
        device_args = self._prepare_group_args(sunsim.commgroup.GlobalTensor, group, rank_args, rank_index)
        staged = group._tensors

        if self.abi.requires_sucomm:
            memory = getattr(group, "_tilelang_symmetric_memory", None)
            for target in self.abi.peer_writable_dram:
                name = self.abi.device_param_names[target.index]
                if memory is None:
                    raise ValueError(f"Declare remote-writable DRAM argument {name!r} with SymmetricMemory.create before launch.")
                memory.validate_tensor(name, [args[target.index] for args in device_args])

            if memory is None:
                # Building the implicit control and signal slots consumes the
                # group's one declaration. Reject bad user arrays first.
                self._check_staged_tensors(sunsim, group, device_args, staged)
                memory = SunsimSymmetricMemory.build(group, self.abi.dram_memory_signal_count, {})
                staged = (*memory.controls, *memory.signals)
            bindings = memory.prepare_launch(self.abi.dram_memory_signal_count)
            for args, hidden in zip(device_args, bindings, strict=True):
                args.extend(hidden)
        self._check_staged_tensors(sunsim, group, device_args, staged)
        if not self.abi.requires_proxy:
            return self._launch_group(group, artifact, device_args, timeout, workdir)

        with self._proxy_launches(group, artifact.proxy_elf_path):
            return self._launch_group(group, artifact, device_args, timeout, workdir)

    @staticmethod
    @contextmanager
    def _proxy_launches(group, proxy_elf: Path):
        # SunSim retains both registrations for replay. A proxy compute ELF
        # cannot run without its CCU, so restore the pair even on launch errors.
        compute = group._compute_launches
        comm = group._comm_launches
        saved_compute, saved_comm = compute.copy(), comm.copy()
        try:
            for rank in range(len(group)):
                group[rank].comm.launch(proxy_elf, SUNMMIO_PROXY_ENTRY, args=[])
            yield
        finally:
            compute.clear()
            compute.update(saved_compute)
            comm.clear()
            comm.update(saved_comm)

    @staticmethod
    def _launch_group(group, artifact, device_args, timeout, workdir):
        for rank, args in enumerate(device_args):
            group[rank].compute.launch(artifact.elf_path, artifact.runtime_kernel_name, args=args)
        return group.run(timeout=timeout, working_dir=workdir)

    def _check_staged_tensors(self, sunsim: Any, group: Any, device_args: Sequence[Sequence[Any]], tensors: Sequence[Any]) -> None:
        def label(tensor: Any) -> str:
            args = zip(self.abi.device_param_names, device_args[tensor.device], strict=False)
            name = next((name for name, arg in args if arg is tensor), None)
            memory = getattr(group, "_tilelang_symmetric_memory", None)
            if name is None and isinstance(memory, SunsimSymmetricMemory):
                name = memory.allocation_name(tensor)
            key = repr(name) if name is not None else f"slot {tensor.slot}"
            return f"Sunmmio rank {tensor.device} staged tensor {key}"

        # CommGroup stages every supplied array, including tensors omitted
        # from this kernel. GlobalTensor.array can change between launches.
        for tensor in tensors:
            array = tensor.array
            if array is None:
                continue
            if not isinstance(array, np.ndarray):
                raise TypeError(f"{label(tensor)} requires a NumPy array, got {type(array).__name__}.")
            if array.dtype != tensor.dtype:
                raise TypeError(f"{label(tensor)} requires dtype {tensor.dtype}, got {array.dtype}.")
            if array.shape != tensor.shape:
                raise ValueError(f"{label(tensor)} requires shape {tensor.shape}, got {array.shape}.")

            # Match the padded shards written by SunSim without copying the data.
            try:
                shape = sunsim.commgroup.local_padded_shape(array.shape, tensor.placement, sunsim.commgroup.MESH, tensor.layout)
            except sunsim.LayoutValidationError as exc:
                raise ValueError(f"{label(tensor)} has invalid layout for shape {array.shape}. {exc}") from exc
            size = math.prod(shape) * array.itemsize
            _, capacity = group._tensor_slots[tensor.slot]
            if size != capacity or tensor.local_bytes != capacity:
                raise ValueError(f"{label(tensor)} reserves {capacity} bytes per core, declared {tensor.local_bytes}, staged {size}.")
            if shape != tensor.local_shape:
                raise ValueError(f"{label(tensor)} requires per-core shape {tensor.local_shape}, got {shape}.")

    def _prepare_group_args(
        self,
        global_tensor_type: type,
        group: Any,
        rank_args: Sequence[Sequence[Any]],
        rank_index: int,
    ) -> list[list[Any]]:
        tensor_ids = set()
        if any(not param.is_scalar() for param in self.params):
            # CommGroup keeps the allocation records for its GlobalTensor objects.
            tensors = getattr(group, "_tensors", None)
            if tensors is None:
                raise RuntimeError("Sunmmio tensor validation requires Sunsim CommGroup tensor allocation records.")
            tensor_ids = {id(tensor) for tensor in tensors}
            covered = {self.abi.device_param_names[t.index] for t in (*self.abi.local_dram, *self.abi.peer_writable_dram)}
            for name, param in zip(self.abi.public_param_names, self.params, strict=True):
                if not param.is_scalar() and name not in covered:
                    raise ValueError(f"Missing per-core DRAM layout for Sunmmio tensor argument {name!r}.")

        func = _require_primary_prim_func(self.ir_module)
        tensor_meta = func.attrs.get("tensor_meta", {}) if func.attrs else {}
        device_args = []
        rank_bindings = []
        for rank, values in enumerate(rank_args):
            args = list(values)
            args.insert(rank_index, rank)
            self._validate_abi_arg_count(args)
            for index, param in enumerate(self.params):
                value = args[index]
                if param.is_scalar():
                    if isinstance(value, global_tensor_type):
                        raise TypeError(f"Sunmmio chip {rank} argument {index} is a scalar slot, got a GlobalTensor.")
                elif not isinstance(value, global_tensor_type) or value.device != rank:
                    raise TypeError(
                        f"Sunmmio chip {rank} argument {index} must be a GlobalTensor allocated with group[{rank}].global_tensor."
                    )
                elif id(value) not in tensor_ids:
                    raise ValueError(
                        f"Sunmmio chip {rank} argument {index} must belong to the launch CommGroup. "
                        f"Allocate it with group[{rank}].global_tensor."
                    )
            runtime_args = self.abi.materialize_runtime_args(args, self._resolve_sunsim_marker_dim)
            device_args.append(runtime_args)
            rank_bindings.append(self._bind_rank_shapes(rank, tensor_meta, args, runtime_args))

        for target in self.abi.peer_writable_dram:
            index = target.index
            name = self.abi.device_param_names[index]
            # Each sender computes the peer address using its own launch
            # scalars. Every potential receiver must cover the largest span.
            required = target.required_peer_bytes(rank_bindings, name)
            for rank, args in enumerate(device_args):
                self._check_dram_tensor(args[index], target.dtype, required, f"Sunmmio rank {rank} remote-writable DRAM argument {name!r}")

        for rank, (args, bindings) in enumerate(zip(device_args, rank_bindings, strict=True)):
            for target in self.abi.local_dram:
                name = self.abi.device_param_names[target.index]
                self._check_dram_tensor(
                    args[target.index], target.dtype, target.required_bytes(bindings), f"Sunmmio rank {rank} DRAM argument {name!r}"
                )
            for name, meta in tensor_meta.items():
                if name in bindings:
                    self._check_rank_tensor(bindings[name], meta, f"Sunmmio rank {rank} argument {name!r}")
        return device_args

    @classmethod
    def _check_rank_tensor(cls, tensor: Any, meta: Any, label: str) -> None:
        if "rank_shape" in meta:
            expected = meta["rank_shape"]
            actual = cls._sunsim_marker_shape(tensor)
            if len(actual) != len(expected):
                raise ValueError(f"{label} requires a rank-{len(expected)} tensor, got shape {actual}.")
            # Dynamic dimensions were already resolved in _bind_rank_shapes.
            for dim, expr in enumerate(expected):
                if isinstance(expr, tir.IntImm) and actual[dim] != int(expr):
                    raise ValueError(f"{label} shape[{dim}] must be {int(expr)}, got {actual[dim]}.")
        if "placement" in meta:
            _, row_dim, _, col_dim = meta["placement"]
            expected_dims = (int(row_dim), int(col_dim))
            actual_dims = tuple(getattr(axis, "dim", -1) for axis in getattr(tensor, "placement", ()))
            if actual_dims != expected_dims:
                raise ValueError(f"{label} requires placement dimensions {expected_dims}, got {actual_dims}.")

    @staticmethod
    def _check_dram_tensor(tensor: Any, dtype: str, required: int, label: str) -> None:
        actual = getattr(tensor, "dtype", None)
        if str(actual) != dtype:
            raise TypeError(f"{label} requires dtype {dtype}, got {actual}.")
        capacity = getattr(tensor, "local_bytes", None)
        if capacity is None or capacity < required:
            raise ValueError(f"{label} requires at least {required} bytes per core, got {capacity}.")

    def _bind_rank_shapes(self, rank: int, tensor_meta: Any, args: Sequence[Any], runtime_args: Sequence[Any]) -> dict[str, Any]:
        # CommGroup bypasses the host packed API. Validate the same dynamic
        # dimensions, even if a scalar was projected out of the device ABI.
        bindings = dict(zip(self.abi.device_param_names, runtime_args, strict=True))
        dimensions = []
        for index, name in enumerate(self.abi.public_param_names):
            if name not in tensor_meta:
                bindings.setdefault(name, args[index])
                continue
            for dim, expr in enumerate(tensor_meta[name].get("rank_shape", ())):
                if isinstance(expr, tir.IntImm):
                    continue
                actual = self._resolve_sunsim_marker_dim(args[index], "shape", dim)
                if isinstance(expr, tir.Var):
                    bindings.setdefault(expr.name, actual)
                dimensions.append((name, dim, expr, actual))

        for name, dim, expr, actual in dimensions:
            expected = resolve_dimension(expr, bindings)
            if actual != expected:
                raise ValueError(f"Sunmmio rank {rank} argument {name!r} shape[{dim}] must be {expected}, got {actual}.")
        return bindings

    @staticmethod
    def _import_sunsim():
        try:
            import sunsim  # type: ignore[import-not-found]
        except ImportError as err:
            raise ImportError(
                "sunmmio_sunsim execution requires the sunsim Python package. "
                "Install TileLang with the sunmmio-sunsim extra, or set PYTHONPATH "
                "to compiler-samples/sunsim/src."
            ) from err
        return sunsim

    def _prepare_sunsim_args(self, args: Sequence[Any], sunsim) -> list[Any]:
        args = self._prepare_explicit_args(args)

        marker_types = (sunsim.Input, sunsim.Output, sunsim.Inout)
        descriptor_type = sunsim.Descriptor
        for index, (arg, param) in enumerate(zip(args[: self.abi.public_arg_count], self.params)):
            if param.is_scalar():
                if isinstance(arg, marker_types):
                    raise TypeError(
                        f"Sunmmio sunsim argument {index} is a scalar slot, but got {type(arg).__name__}. "
                        "Use scalar values or an explicit sunsim.Descriptor when the kernel ABI expects a descriptor pointer."
                    )
                continue

            if isinstance(arg, descriptor_type):
                raise TypeError(
                    f"Sunmmio sunsim argument {index} is a tensor slot, but got sunsim.Descriptor. "
                    "Pass Descriptor only for descriptor pointer parameters."
                )
            if not isinstance(arg, marker_types):
                raise TypeError(
                    f"Sunmmio sunsim argument {index} is a tensor slot; expected sunsim.Input, "
                    f"sunsim.Output, or sunsim.Inout, got {type(arg).__name__}."
                )

        return self.abi.materialize_runtime_args(args, self._resolve_sunsim_marker_dim)

    @staticmethod
    def _sunsim_marker_shape(marker: Any) -> tuple[int, ...]:
        shape = getattr(marker, "shape", None)
        if shape is not None:
            return tuple(int(dim) for dim in shape)

        array = getattr(marker, "array", None)
        if array is not None:
            return tuple(int(dim) for dim in array.shape)

        data = getattr(marker, "data", None)
        if data is not None:
            return tuple(int(dim) for dim in data.shape)

        raise ValueError(f"Cannot infer shape from sunsim marker {type(marker).__name__}.")

    @classmethod
    def _resolve_sunsim_marker_dim(cls, marker: Any, source_kind: RuntimeScalarSourceKind, dim_index: int) -> int:
        if source_kind == "shape":
            shape = cls._sunsim_marker_shape(marker)
            if dim_index >= len(shape):
                raise ValueError(f"Cannot infer dynamic shape dim {dim_index} from sunsim marker with shape {shape}.")
            return int(shape[dim_index])

        raise NotImplementedError(
            "Sunmmio sunsim dynamic stride ABI inference is not implemented yet. "
            "Pass explicit scalar ABI arguments for stride-dependent kernels."
        )

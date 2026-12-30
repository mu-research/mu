"""Host-side validation and Program metadata for `Op.GATHER`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mu.dim import resolve_shape
from mu.dtype import dtypes
from mu.stitch import Op
from mu.storage import Buffer


@dataclass(frozen=True)
class GatherSpec:
    """Captured validation metadata for one gather node in a Program."""

    indices_slot: int
    indices_shape: tuple
    table_shape: tuple
    table_slot: int | None


def _check_gather_node(node):
    if len(node.inputs) != 2:
        raise ValueError("GATHER needs table and indices inputs")
    table, indices = node.inputs
    if tuple(node.arg or ()) != (0,):
        raise ValueError(f"GATHER supports axis 0 only, got {node.arg!r}")
    if indices.op is not Op.INPUT:
        raise ValueError("GATHER indices must be an Op.INPUT leaf Tensor")
    if getattr(table.dtype, "kind", None) != "float" or getattr(
        table.dtype, "bits", None
    ) not in (16, 32):
        raise TypeError(
            f"GATHER table must be float16, bfloat16, or float32, got {table.dtype}"
        )
    if (
        getattr(indices.dtype, "kind", None) != "int"
        or getattr(indices.dtype, "bits", None) != 32
    ):
        raise TypeError(f"GATHER indices must be int32, got {indices.dtype}")
    if not table.shape:
        raise ValueError("GATHER table must have rank >= 1")
    expected = tuple(indices.shape) + tuple(table.shape[1:])
    if tuple(node.shape) != expected:
        raise ValueError(f"GATHER output shape {node.shape} != {expected}")
    return table, indices


def _iter_gathers(stitch):
    for node in stitch.topo_sort():
        if node.op is Op.GATHER:
            yield _check_gather_node(node)


def _resolved_numel(shape, env, what: str) -> int:
    resolved = resolve_shape(tuple(shape), env)
    total = 1
    for dim in resolved:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"gather {what} has invalid dim {dim!r}")
        total *= dim
    return total


def _validate_values(
    indices_buf,
    indices_shape,
    table_shape,
    env: dict[str, int],
    table_buf,
) -> None:
    if not isinstance(indices_buf, Buffer):
        raise ValueError("gather indices must be bound to a Buffer")
    if indices_buf.dtype is not dtypes.int32:
        raise TypeError(f"gather indices must be int32, got {indices_buf.dtype}")
    count = _resolved_numel(indices_shape, env, "indices shape")
    if indices_buf.numel < count:
        raise ValueError(
            f"gather indices buffer has {indices_buf.numel} elements, need {count}"
        )
    table_dims = resolve_shape(tuple(table_shape), env)
    if not table_dims:
        raise ValueError("gather table must have rank >= 1")
    rows = table_dims[0]
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(f"gather table has invalid row dim {rows!r}")
    if table_buf is not None:
        if not isinstance(table_buf, Buffer):
            raise ValueError("gather table must be bound to a Buffer")
        if table_buf.dtype not in (
            dtypes.float16,
            dtypes.bfloat16,
            dtypes.float32,
        ):
            raise TypeError(
                "gather table must be float16, bfloat16, or float32, "
                f"got {table_buf.dtype}"
            )
        table_numel = 1
        for dim in table_dims:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(f"gather table has invalid dim {dim!r}")
            table_numel *= dim
        if table_buf.numel < table_numel:
            raise ValueError(
                f"gather table buffer has {table_buf.numel} elements, "
                f"need {table_numel}"
            )
    values = indices_buf.to_list()[:count]
    for position, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"gather index at {position} is not an int: {value!r}")
        if value < 0 or value >= rows:
            raise ValueError(
                f"gather index {value} at position {position} outside [0, {rows})"
            )


def validate_gathers(
    stitch,
    sym_env: dict[str, int],
    resolve_buffer: Callable[[Any], Any],
) -> None:
    """Validate every leaf gather's indices against its resolved table rows."""
    for table, indices in _iter_gathers(stitch):
        indices_buf = resolve_buffer(indices)
        if not isinstance(indices_buf, Buffer):
            raise ValueError("gather indices leaf must own a realized Buffer")
        table_buf = None
        if table.op is Op.INPUT:
            table_buf = resolve_buffer(table)
            if not isinstance(table_buf, Buffer):
                raise ValueError("gather table leaf must own a realized Buffer")
        _validate_values(
            indices_buf,
            tuple(indices.shape),
            tuple(table.shape),
            sym_env,
            table_buf,
        )


def collect_gather_specs(stitch, plan) -> tuple[GatherSpec, ...]:
    """Snapshot slot/shape metadata for `Program.replay` pre-dispatch checks."""
    specs: list[GatherSpec] = []
    for table, indices in _iter_gathers(stitch):
        try:
            indices_slot = plan.slot_of(indices)
        except KeyError:
            raise ValueError(
                "gather indices input is not in the captured program"
            ) from None
        table_slot = None
        if table.op is Op.INPUT:
            try:
                table_slot = plan.slot_of(table)
            except KeyError:
                raise ValueError(
                    "gather table input is not in the captured program"
                ) from None
        specs.append(
            GatherSpec(
                indices_slot,
                tuple(indices.shape),
                tuple(table.shape),
                table_slot,
            )
        )
    return tuple(specs)


def validate_gather_specs(
    specs: tuple[GatherSpec, ...],
    bindings: dict[int, Buffer],
    sym_env: dict[str, int],
) -> None:
    """Validate gather bindings before Program replay dispatch (no GPU wait)."""
    for spec in specs:
        indices_buf = bindings.get(spec.indices_slot)
        if not isinstance(indices_buf, Buffer):
            raise ValueError(
                f"gather indices slot {spec.indices_slot} is not bound to a Buffer"
            )
        table_buf = None
        if spec.table_slot is not None:
            table_buf = bindings.get(spec.table_slot)
            if not isinstance(table_buf, Buffer):
                raise ValueError(
                    f"gather table slot {spec.table_slot} is not bound to a Buffer"
                )
        _validate_values(
            indices_buf,
            spec.indices_shape,
            spec.table_shape,
            sym_env,
            table_buf,
        )


__all__ = [
    "GatherSpec",
    "collect_gather_specs",
    "validate_gather_specs",
    "validate_gathers",
]

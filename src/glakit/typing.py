from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, TypeGuard, TypeVar, overload

import numpy as np
import numpy.typing as npt
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypeForm

PathLike = str | Path

if TYPE_CHECKING:
    import pandas as pd
    import torch  # pyright: ignore[reportMissingImports]

    type Tensor = torch.Tensor
    TensorOrArray = TypeVar("TensorOrArray", torch.Tensor, npt.NDArray)

_intlike_dtype = np.dtype[np.integer]
type Int1DArray[N: int] = np.ndarray[tuple[N], np.dtype[np.int_]]
type Int2DArray[M: int, N: int] = np.ndarray[tuple[M, N], np.dtype[np.int_]]
type Int3DArray[M: int, N: int, P: int] = np.ndarray[tuple[M, N, P], np.dtype[np.int_]]
type RecursiveIntlist = list[int] | list[RecursiveIntlist]
type IntArrayLike = npt.NDArray[np.integer] | int | RecursiveIntlist
type Int1DArrayLikeStrict[N: int] = np.ndarray[tuple[N], _intlike_dtype] | Sequence[int]
type Int1DArrayLike[N: int] = np.ndarray[tuple[()], _intlike_dtype] | int | Int1DArrayLikeStrict[N]
type Int2DArrayLike[M: int, N: int] = (
    np.ndarray[tuple[M, N], _intlike_dtype] | Sequence[Sequence[int]] | Int1DArrayLike[N]
)
type Int3DArrayLike[M: int, N: int, P: int] = (
    np.ndarray[tuple[M, N, P], _intlike_dtype] | Sequence[Sequence[Sequence[int]]] | Int2DArrayLike[M, N]
)

_bool_dtype = np.dtype[np.bool_]
type Bool1DArray[N: int] = np.ndarray[tuple[N], _bool_dtype]
type Bool2DArray[M: int, N: int] = np.ndarray[tuple[M, N], _bool_dtype]
type RecursiveBoollist = list[bool] | list[RecursiveBoollist]
type BoolArrayLike = npt.NDArray[np.bool_] | bool | RecursiveBoollist
type Bool1DArrayLike[N: int] = np.ndarray[tuple[N], _bool_dtype] | bool | Sequence[bool]
type Bool2DArrayLike[M: int, N: int] = (
    np.ndarray[tuple[M, N], _bool_dtype] | Sequence[Sequence[bool]] | Bool1DArrayLike[N]
)


_reallike_dtype = np.dtype[np.floating | np.integer]
type RecursiveFloatlist = list[float] | list[RecursiveFloatlist]
type FloatArrayLike = npt.NDArray[np.floating] | float | RecursiveFloatlist
type Float1DArray[N: int] = np.ndarray[tuple[N], np.dtype[np.float64]]
type Float2DArray[M: int, N: int] = np.ndarray[tuple[M, N], np.dtype[np.float64]]
type Float3DArray[M: int, N: int, P: int] = np.ndarray[tuple[M, N, P], np.dtype[np.float64]]
type Float1DArrayLikeStrict[N: int] = np.ndarray[tuple[N], _reallike_dtype] | Sequence[float]
type Float1DArrayLike[N: int] = np.ndarray[tuple[()], _reallike_dtype] | float | Float1DArrayLikeStrict[N]
type Float2DArrayLike[M: int, N: int] = (
    np.ndarray[tuple[M, N], _reallike_dtype] | Sequence[Float1DArrayLike[N]] | Float1DArrayLike[N]
)
type Float3DArrayLike[M: int, N: int, P: int] = (
    np.ndarray[tuple[M, N, P], _reallike_dtype] | Sequence[Float2DArrayLike[M, N]] | Float2DArrayLike[M, N]
)


def as_float_1d[N: int](arr: Float1DArrayLike[N]) -> Float1DArray[N]:
    arr = np.atleast_1d(arr).astype(np.float64)
    assert arr.ndim == 1, f"Expected a 1D array, got array with shape {arr.shape}"
    return arr  # type: ignore


def as_float_2d[M: int, N: int](arr: Float2DArrayLike[M, N]) -> Float2DArray[M, N]:
    arr = np.atleast_2d(arr).astype(np.float64)
    assert arr.ndim == 2, f"Expected a 2D array, got array with shape {arr.shape}"
    return arr  # type: ignore


def as_float_3d[M: int, N: int, P: int](arr: Float3DArrayLike[M, N, P]) -> Float3DArray[M, N, P]:
    arr = np.atleast_3d(arr).astype(np.float64)
    assert arr.ndim == 3, f"Expected a 3D array, got array with shape {arr.shape}"
    return arr  # type: ignore


def as_bool_1d[N: int](arr: Bool1DArrayLike[N]) -> Bool1DArray[N]:
    arr = np.atleast_1d(arr).astype(np.bool_)
    assert arr.ndim == 1, f"Expected a 1D array, got array with shape {arr.shape}"
    return arr  # type: ignore


def as_bool_2d[M: int, N: int](arr: Bool2DArrayLike[M, N]) -> Bool2DArray[M, N]:
    arr = np.atleast_2d(arr).astype(np.bool_)
    assert arr.ndim == 2, f"Expected a 2D array, got array with shape {arr.shape}"
    return arr  # type: ignore


def as_int_1d[N: int](arr: Int1DArrayLike[N]) -> Int1DArray[N]:
    arr = np.atleast_1d(arr).astype(np.int_)
    assert arr.ndim == 1, f"Expected a 1D array, got array with shape {arr.shape}"
    return arr  # type: ignore


def as_int_2d[M: int, N: int](arr: Int2DArrayLike[M, N]) -> Int2DArray[M, N]:
    arr = np.atleast_2d(arr).astype(np.int_)
    assert arr.ndim == 2, f"Expected a 2D array, got array with shape {arr.shape}"
    return arr  # type: ignore


def as_int_3d[M: int, N: int, P: int](arr: Int3DArrayLike[M, N, P]) -> Int3DArray[M, N, P]:
    arr = np.atleast_3d(arr).astype(np.int_)
    assert arr.ndim == 3, f"Expected a 3D array, got array with shape {arr.shape}"
    return arr  # type: ignore


type FloatPair = np.ndarray[tuple[Literal[2]], np.dtype[np.float64]]
type FloatPairTuple = tuple[float, float]
type FloatPairLike = FloatPairTuple | list[float | int] | npt.NDArray[np.floating | np.integer]

type FloatPairArray[N: int] = np.ndarray[tuple[N, Literal[2]], np.dtype[np.float64]]
type FloatPairArrayLike = (
    npt.NDArray[np.floating | np.integer]
    | list[float | int]
    | list[list[float | int]]
    | FloatPairTuple
    | Sequence[FloatPairTuple]
    | Sequence[FloatPair]
    | dict[int, float | int]
)
type FloatPairMap[M: int, N: int] = np.ndarray[tuple[M, N, Literal[2]], np.dtype[np.float64]]
type Float32PairMap[M: int, N: int] = np.ndarray[tuple[M, N, Literal[2]], np.dtype[np.float32]]
type FloatPairVolume[M: int, N: int, P: int] = np.ndarray[tuple[M, N, P, Literal[2]], np.dtype[np.float64]]


def as_float_pair(pair: FloatPairLike) -> FloatPair:
    arr = np.asarray(pair, dtype=np.float64)
    assert arr.shape == (2,), "The provided input cannot be converted to a 2D point."
    return arr  # type: ignore


def as_float_pairs(pairs: FloatPairArrayLike, copy: bool | None = None) -> FloatPairArray[Any]:
    arr = (
        np.array(list(pairs.items()), dtype=np.float64)
        if isinstance(pairs, dict)
        else np.asarray(pairs, dtype=np.float64, copy=copy)
    )
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    assert arr.ndim == 2 and arr.shape[1] == 2, "The provided input cannot be converted to a 2D array of shape (N, 2)."
    return arr  # type: ignore


def as_float_pairs_map(pairs: Float3DArrayLike) -> FloatPairMap[Any, Any]:
    arr = np.asarray(pairs, dtype=np.float64)
    assert arr.ndim == 3 and arr.shape[2] == 2, (
        "The provided input cannot be converted to a 3D array of shape (N, M, 2)."
    )
    return arr  # type: ignore


type IntPair = np.ndarray[tuple[Literal[2]], np.dtype[np.int_]]
type IntPairTuple = tuple[int, int]
type IntPairArray[N: int] = np.ndarray[tuple[N, Literal[2]], np.dtype[np.int_]]
type IntPairArrayLike = (
    npt.NDArray[np.integer] | list[int] | list[list[int]] | IntPairTuple | Sequence[IntPairTuple] | dict[int, int]
)
type IntPairMap[M: int, N: int] = np.ndarray[tuple[M, N, Literal[2]], np.dtype[np.int_]]


def as_int_pairs(pairs: IntPairArrayLike) -> IntPairArray[Any]:
    arr = np.array(list(pairs.items()), dtype=np.int_) if isinstance(pairs, dict) else np.asarray(pairs, dtype=np.int_)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    assert arr.ndim == 2 and arr.shape[1] == 2, "The provided input cannot be converted to a 2D array of shape (N, 2)."
    return arr  # type: ignore


def as_int_pairs_map(pairs: Int3DArrayLike) -> IntPairMap[Any, Any]:
    arr = np.asarray(pairs, dtype=np.int_)
    assert arr.ndim == 3 and arr.shape[2] == 2, (
        "The provided input cannot be converted to a 3D array of shape (N, M, 2)."
    )
    return arr  # type: ignore


type BoolPair = np.ndarray[tuple[Literal[2]], np.dtype[np.bool_]]
type BoolPairTuple = tuple[bool, bool]
type BoolPairArray[N: int] = np.ndarray[tuple[N, Literal[2]], np.dtype[np.bool_]]
type BoolPairArrayLike = npt.NDArray[np.bool_] | list[bool] | list[list[bool]] | BoolPairTuple | Sequence[BoolPairTuple]


def as_bool_pairs(pairs: BoolPairArrayLike) -> BoolPairArray[Any]:
    arr = np.asarray(pairs, dtype=np.bool_)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    assert arr.ndim == 2 and arr.shape[1] == 2, "The provided input cannot be converted to a 2D array of shape (N, 2)."
    return arr  # type: ignore


type Index = int
type Indices = npt.NDArray[np.int_]
type IndicesLike = Index | npt.NDArray[np.integer] | list[int] | pd.Series


def is_torch_tensor(x) -> TypeGuard[torch.Tensor]:
    """Check if the input is a torch.Tensor.

    If the type of the input not named "Tensor", it will return False without importing torch.
    """
    if type(x).__qualname__ == "Tensor":
        try:
            import torch  # pyright: ignore[reportMissingImports]
        except ImportError:
            return False
        return isinstance(x, torch.Tensor)
    return False


######################################################
##  === TypedKey and TypedKeyDict ===
######################################################
@dataclass(frozen=True)
class TypedKey[K: Hashable, T]:
    """A hashable key paired with a type specification for runtime validation and static type inference.

    Warning
    -------
    Static type inference for complex types (such as ``int | None``) relies on PEP 747 (``TypeForm``):
    - **Pylance / Pyright**: Enable ``"python.analysis.enableExperimentalFeatures": true`` in VS Code settings.
    - **Mypy (>= 1.19)**: Enable ``--enable-incomplete-feature=TypeForm`` or add
      ``enable_incomplete_feature = ["TypeForm"]`` under ``[tool.mypy]`` in ``pyproject.toml``.
    """

    key: K
    type: TypeForm[T]
    strict: bool = field(default=False, kw_only=True)
    _adapter: TypeAdapter[T] = field(init=False, repr=False, compare=False)

    @staticmethod
    @cache
    def _cached_adapter(tp: Any) -> TypeAdapter[Any]:
        return TypeAdapter(tp)

    def __post_init__(self) -> None:
        try:
            adapter = self._cached_adapter(self.type)
        except TypeError:
            adapter = TypeAdapter(self.type)
        object.__setattr__(self, "_adapter", adapter)

    def validate(self, value: Any, *, strict: bool | None = None) -> T:
        """Validate that the given value matches the key's expected type."""
        use_strict = self.strict if strict is None else strict
        try:
            return self._adapter.validate_python(value, strict=use_strict)
        except ValidationError as exc:
            raise TypeError(
                f"Invalid value for key '{self.key}': expected {self.type}, got {type(value).__name__}.\n{exc}"
            ) from None

    def __str__(self) -> str:
        return str(self.key)

    def __repr__(self) -> str:
        return f"TypedKey(key={self.key!r}, type={self.type}, strict={self.strict})"


class _MissingType:
    def __repr__(self) -> str:
        return "<MISSING>"


_MISSING: Final = _MissingType()


@dataclass(frozen=True, kw_only=True)
class DefaultKey[K: Hashable, T](TypedKey[K, T]):
    """A TypedKey that guarantees a fallback default value or factory."""

    default: T | _MissingType = _MISSING
    default_factory: Callable[[], T] | None = None
    copy_default: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()

        has_default = self.default is not _MISSING
        has_factory = self.default_factory is not None

        if has_default and has_factory:
            raise ValueError("Specify exactly one of 'default' or 'default_factory'.")
        if not has_default and not has_factory:
            try:
                self.type()
            except Exception:  # noqa: BLE001
                raise ValueError(
                    "DefaultKey must have either a default value, a default factory, or a type with a no-argument constructor."
                )

        if not isinstance(self.default, _MissingType):
            self.validate(self.default)

    def get_default(self) -> T:
        """Return the validated default value (or compute it via default_factory)."""
        if not isinstance(self.default, _MissingType):
            return copy.copy(self.default) if self.copy_default else self.default
        if self.default_factory is not None:
            return self.validate(self.default_factory())
        try:
            return self.validate(self.type())
        except Exception:  # noqa: BLE001
            raise RuntimeError(f"DefaultKey '{self.key}' was initialized without a default.")


class TypedKeyDict[K: Hashable, V](dict[K, V]):
    """A standard dictionary subclass supporting TypedKey lookups alongside raw keys.

    Values are always stored under ``key.key``, allowing seamless interoperability
    with standard dictionary access and serialization (e.g., JSON).
    """

    @overload
    def __getitem__[T](self, key: TypedKey[K, T]) -> T: ...
    @overload
    def __getitem__(self, key: K) -> V: ...
    def __getitem__(self, key: K | TypedKey[K, Any]) -> Any:
        if isinstance(key, TypedKey):
            return key.validate(super().__getitem__(key.key))
        return super().__getitem__(key)

    @overload
    def __setitem__[T](self, key: TypedKey[K, T], value: T) -> None: ...
    @overload
    def __setitem__(self, key: K, value: V) -> None: ...
    def __setitem__(self, key: K | TypedKey[K, Any], value: Any) -> None:
        if isinstance(key, TypedKey):
            key.validate(value)
            super().__setitem__(key.key, value)
        else:
            super().__setitem__(key, value)

    def __delitem__(self, key: K | TypedKey[K, Any]) -> None:
        if isinstance(key, TypedKey):
            super().__delitem__(key.key)
        else:
            super().__delitem__(key)

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key.key if isinstance(key, TypedKey) else key)

    def resolve[T](self, key: DefaultKey[K, T]) -> T:
        """Return the stored value for a DefaultKey, or its built-in default if absent."""
        value = super().get(key.key, _MISSING)
        if value is not _MISSING:
            return key.validate(value)
        return key.get_default()

    @overload
    def get[T](self, key: DefaultKey[K, T], /) -> T: ...
    @overload
    def get[T](self, key: TypedKey[K, T], default: None = None, /) -> T | None: ...
    @overload
    def get[T, D](self, key: TypedKey[K, T], default: T | D, /) -> T | D: ...
    @overload
    def get(self, key: K, default: None = None, /) -> V | None: ...
    @overload
    def get[D](self, key: K, default: V | D, /) -> V | D: ...
    def get(self, key: K | TypedKey[K, Any], default: Any = _MISSING, /) -> Any:  # type: ignore[override]
        if isinstance(key, TypedKey):
            value = super().get(key.key, _MISSING)
            if value is not _MISSING:
                return key.validate(value)
            if default is not _MISSING:
                return default
            if isinstance(key, DefaultKey):
                return key.get_default()
            return None

        value = super().get(key, _MISSING)
        if value is not _MISSING:
            return value
        return None if default is _MISSING else default

    @overload
    def pop[T](self, key: TypedKey[K, T], /) -> T: ...
    @overload
    def pop[T, D](self, key: TypedKey[K, T], default: T | D, /) -> T | D: ...
    @overload
    def pop(self, key: K, /) -> V: ...
    @overload
    def pop[D](self, key: K, default: V | D, /) -> V | D: ...
    def pop(self, key: K | TypedKey[K, Any], default: Any = _MISSING, /) -> Any:  # type: ignore[override]
        if isinstance(key, TypedKey):
            value = super().get(key.key, _MISSING)
            if value is _MISSING:
                if default is not _MISSING:
                    return default
                raise KeyError(key.key)
            validated = key.validate(value)
            super().__delitem__(key.key)
            return validated

        if default is _MISSING:
            return super().pop(key)
        return super().pop(key, default)

    @overload
    def setdefault[T](self, key: TypedKey[K, T], default: T, /) -> T: ...
    @overload
    def setdefault(self, key: K, default: V, /) -> V: ...
    @overload
    def setdefault(self: TypedKeyDict[K, Any], key: K, default: None = None, /) -> Any: ...
    def setdefault(self, key: K | TypedKey[K, Any], default: Any = None, /) -> Any:  # type: ignore[override]
        if isinstance(key, TypedKey):
            value = super().get(key.key, _MISSING)
            if value is not _MISSING:
                return key.validate(value)
            key.validate(default)
            super().__setitem__(key.key, default)
            return default

        return super().setdefault(key, default)

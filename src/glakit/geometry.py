from __future__ import annotations

import functools
import math
import os
import sys
import warnings
from collections.abc import Iterable, Iterator, Sequence
from contextlib import nullcontext
from types import EllipsisType, GenericAlias
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Never, Self, overload

import numpy as np
import numpy.typing as npt

from . import if_none
from .typing import (
    Bool1DArray,
    Bool2DArray,
    Float1DArray,
    Float2DArray,
    FloatPair,
    FloatPairArray,
    FloatPairTuple,
    Int1DArray,
    Int2DArray,
    IntPair,
    IntPairArray,
    IntPairTuple,
)

_INT_MAX = int(np.iinfo(np.int64).max)
_INT_MIN = int(np.iinfo(np.int64).min)


if TYPE_CHECKING:
    from pydantic import GetCoreSchemaHandler
    from pydantic_core import CoreSchema

    class _GeomOpsMixin[
        SelfT,
        FloatSelfT,
        IntRectT,
        FloatRectT,
        IntArrayT,
        FloatArrayT,
        IntOtherT,
        FloatOtherT,
    ]:
        """Unified static typing mixin enforcing arithmetic precedence:
        IntPoint < Point < IntRect < Rect < IntPointArray < PointArray.

        - SelfT: The type of the implementing class (e.g., Point, IntPoint, Rect, IntRect, etc.)
        - FloatSelfT: The type of the implementing class with float coordinates (e.g., Point, Rect, PointArray).
        - IntRectT: The type of the integer rectangle (e.g., IntRect).
        - FloatRectT: The type of the floating-point rectangle (e.g., Rect).
        - IntArrayT: The type of the integer array (e.g., IntPointArray).
        - FloatArrayT: The type of the floating-point array (e.g., PointArray).
        - IntOtherT: The type of other integer-like objects (e.g., int, np.integer).
        - FloatOtherT: The type of other float-like objects (e.g., float, np.floating).
        """

        @overload
        def __add__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __add__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __add__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __add__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __add__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __add__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __add__(self, other: Any) -> Any: ...

        @overload
        def __radd__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __radd__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __radd__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __radd__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __radd__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __radd__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __radd__(self, other: Any) -> Any: ...

        @overload
        def __sub__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __sub__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __sub__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __sub__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __sub__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __sub__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __sub__(self, other: Any) -> Any: ...

        @overload
        def __rsub__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __rsub__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __rsub__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __rsub__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __rsub__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __rsub__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __rsub__(self, other: Any) -> Any: ...

        @overload
        def __mul__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __mul__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __mul__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __mul__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __mul__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __mul__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __mul__(self, other: Any) -> Any: ...

        @overload
        def __rmul__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __rmul__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __rmul__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __rmul__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __rmul__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __rmul__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __rmul__(self, other: Any) -> Any: ...

        @overload
        def __floordiv__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __floordiv__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __floordiv__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __floordiv__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __floordiv__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __floordiv__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __floordiv__(self, other: Any) -> Any: ...

        @overload
        def __rfloordiv__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __rfloordiv__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __rfloordiv__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __rfloordiv__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __rfloordiv__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __rfloordiv__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __rfloordiv__(self, other: Any) -> Any: ...

        @overload
        def __mod__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __mod__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __mod__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __mod__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __mod__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __mod__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __mod__(self, other: Any) -> Any: ...

        @overload
        def __rmod__(self, other: IntRectT) -> IntRectT: ...
        @overload
        def __rmod__(self, other: FloatRectT) -> FloatRectT: ...
        @overload
        def __rmod__(self, other: IntArrayT) -> IntArrayT: ...
        @overload
        def __rmod__(self, other: FloatArrayT) -> FloatArrayT: ...
        @overload
        def __rmod__(self, other: IntOtherT) -> SelfT: ...
        @overload
        def __rmod__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __rmod__(self, other: Any) -> Any: ...

        @overload
        def __truediv__(self, other: IntOtherT | FloatOtherT) -> FloatSelfT: ...
        @overload
        def __truediv__(self, other: IntArrayT | FloatArrayT) -> FloatArrayT: ...
        @overload
        def __truediv__(self, other: IntRectT | FloatRectT) -> FloatRectT: ...
        def __truediv__(self, other: Any) -> Any: ...

        @overload
        def __rtruediv__(self, other: IntOtherT | FloatOtherT) -> FloatSelfT: ...
        @overload
        def __rtruediv__(self, other: IntArrayT | FloatArrayT) -> FloatArrayT: ...
        @overload
        def __rtruediv__(self, other: IntRectT | FloatRectT) -> FloatRectT: ...
        def __rtruediv__(self, other: Any) -> Any: ...

        def __neg__(self) -> Self: ...
        def __pos__(self) -> Self: ...
        def __abs__(self) -> Self: ...

    class _ImmutableOpsMixin:
        """Forbid in-place arithmetic operators statically on immutable types (Point, IntPoint, Rect, IntRect)."""

        def __iadd__(self, other: Never) -> Never: ...
        def __isub__(self, other: Never) -> Never: ...
        def __imul__(self, other: Never) -> Never: ...
        def __itruediv__(self, other: Never) -> Never: ...
        def __ifloordiv__(self, other: Never) -> Never: ...
        def __imod__(self, other: Never) -> Never: ...

    class _MutableInPlaceOpsMixin[AllowedOtherT, TrueDivOtherT]:
        """Static typing mixin restricting in-place arithmetic operators to compatible dtypes."""

        def __iadd__(self, other: AllowedOtherT) -> Self: ...
        def __isub__(self, other: AllowedOtherT) -> Self: ...
        def __imul__(self, other: AllowedOtherT) -> Self: ...
        def __ifloordiv__(self, other: AllowedOtherT) -> Self: ...
        def __imod__(self, other: AllowedOtherT) -> Self: ...
        def __itruediv__(self, other: TrueDivOtherT) -> Self: ...

    type NEW_AXIS = None
    type IntLike = int | np.integer[Any]
    type SliceLike = slice | Bool1DArray | Int1DArray | list[int]
    type AxisIndex = IntLike | SliceLike | EllipsisType

    class _PointIndexMixin[CoordT, SliceArrT, PointArr1T, Arr2DT, MatArrT]:
        """Static typing mixin for Point and IntPoint indexing.
        CoordT: The type of the coordinate values (e.g., float, int, etc.)
        SliceArrT: The type of the array returned when slicing (e.g., Float1DArray, Int1DArray, etc.)
        PointArr1T: The 2D array type returned when adding a new axis in front (e.g., FloatPairArray[Literal[1]])
        Arr2DT: The 2D array type returned when slicing and adding a new axis (e.g., Float2DArray[Literal[1,2],Literal[1,2]])
        MatArrT: The type of the matrix array returned when indexing with a matrix (e.g., PointMap[Literal[1], Literal[1]])
        """

        @overload
        def __getitem__(self, key: IntLike) -> CoordT: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def __getitem__(self, key: SliceLike) -> SliceArrT: ...
        @overload
        def __getitem__(
            self,
            key: NEW_AXIS | tuple[NEW_AXIS, EllipsisType],
        ) -> PointArr1T: ...
        @overload
        def __getitem__(
            self,
            key: tuple[SliceLike | EllipsisType, NEW_AXIS] | tuple[NEW_AXIS, SliceLike],
        ) -> Arr2DT: ...
        @overload
        def __getitem__(
            self,
            key: tuple[NEW_AXIS, NEW_AXIS]
            | tuple[EllipsisType, NEW_AXIS, NEW_AXIS]
            | tuple[NEW_AXIS, NEW_AXIS, EllipsisType],
        ) -> MatArrT: ...
        @overload
        def __getitem__(self, key: Any) -> np.ndarray[Any, Any]: ...
        def __getitem__(self, key: Any) -> Any: ...

    class _PointArrayMixin[PointT, SelfT, PointLikeT, ArrayLikeT, CoordT, ColArrT, MatArrT, PointMapT]:
        """Static typing mixin for PointArray and IntPointArray indexing and iteration.
        PointT: Point type returned when indexing a single row (Point | IntPoint).
        SelfT: Array type returned when slicing/masking rows (e.g. PointArray[Any]).
        PointLikeT: Accepted scalar point input for row assignment.
        ArrayLikeT: Accepted array input for slice assignment.
        CoordT: Scalar coordinate type returned by 2D integer indexing (float | int).
        ColArrT: 1D array returned when extracting a single column or row slice (Float1DArray | Int1DArray).
        MatArrT: 2D array returned when sub-slicing columns (FloatPairArray | IntPairArray).
        PointMapT: 3D vector field type returned when inserting a new axis (PointMap | IntPointMap).
        """

        @overload
        def __getitem__(self, key: tuple[IntLike, IntLike]) -> CoordT: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def __getitem__(self, key: IntLike) -> PointT: ...
        @overload
        def __getitem__(
            self,
            key: SliceLike | EllipsisType | tuple[SliceLike | EllipsisType, slice | EllipsisType],
        ) -> SelfT: ...
        @overload
        def __getitem__(
            self,
            key: tuple[SliceLike | EllipsisType, IntLike] | tuple[IntLike, slice | EllipsisType],
        ) -> ColArrT: ...
        @overload
        def __getitem__(
            self,
            key: NEW_AXIS
            | tuple[NEW_AXIS, SliceLike | EllipsisType]
            | tuple[NEW_AXIS, SliceLike, slice]
            | tuple[SliceLike | EllipsisType, NEW_AXIS]
            | tuple[SliceLike, NEW_AXIS, slice],
        ) -> PointMapT: ...
        @overload
        def __getitem__(self, key: Any) -> np.ndarray[Any, Any]: ...
        def __getitem__(self, key: Any) -> Any: ...

        @overload
        def __setitem__(self, key: IntLike, value: PointLikeT) -> None: ...
        @overload
        def __setitem__(
            self,
            key: SliceLike | EllipsisType | tuple[EllipsisType, slice],
            value: ArrayLikeT | PointLikeT,
        ) -> None: ...
        @overload
        def __setitem__(
            self,
            key: tuple[IntLike | SliceLike | EllipsisType, IntLike | slice | EllipsisType],
            value: CoordT | ColArrT | MatArrT,
        ) -> None: ...
        def __setitem__(self, key: Any, value: Any) -> None: ...

        def __iter__(self) -> Iterator[PointT]: ...

    class _PointMapMixin[PointT, RowArrayT, SelfT, PointLikeT, ArrayLikeT, MapLikeT, CoordT, Field2DArrT]:
        """Static typing mixin for PointMap, IntPointMap, and VectorMap indexing.

        - PointT: Point type returned when indexing a single (y, x) cell (e.g. Point).
        - RowArrayT: 1D point array type returned when indexing a row or column (e.g. PointArray[Any]).
        - SelfT: Map type returned when slicing/masking spatial axes (e.g. PointMap[Any, Any]).
        - PointLikeT: Accepted point input for single-cell assignment.
        - ArrayLikeT: Accepted array input for row/column assignment.
        - MapLikeT: Accepted map input for 2D slice assignment.
        - CoordT: Scalar coordinate type returned by 3D integer indexing (float | int).
        - Field2DArrT: 2D scalar field returned when indexing a single coordinate channel (e.g., pm[..., 0]).
        """

        @overload
        def __getitem__(self, key: tuple[IntLike, IntLike, IntLike]) -> CoordT: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def __getitem__(self, key: tuple[IntLike, IntLike]) -> PointT: ...
        @overload
        def __getitem__(self, key: IntLike | tuple[SliceLike, IntLike] | tuple[IntLike, SliceLike]) -> RowArrayT: ...
        @overload
        def __getitem__(
            self,
            key: tuple[EllipsisType, IntLike] | tuple[SliceLike | EllipsisType, SliceLike | EllipsisType, IntLike],
        ) -> Field2DArrT: ...
        @overload
        def __getitem__(
            self,
            key: SliceLike | EllipsisType | tuple[SliceLike, SliceLike],
        ) -> SelfT: ...
        @overload
        def __getitem__(self, key: Any) -> np.ndarray[Any, Any]: ...
        def __getitem__(self, key: Any) -> Any: ...

        @overload
        def __setitem__(self, key: tuple[IntLike, IntLike], value: PointLikeT) -> None: ...
        @overload
        def __setitem__(self, key: IntLike, value: ArrayLikeT | PointLikeT) -> None: ...
        @overload
        def __setitem__(
            self,
            key: SliceLike | EllipsisType | tuple[SliceLike | EllipsisType, SliceLike | EllipsisType],
            value: MapLikeT | ArrayLikeT | PointLikeT | CoordT,
        ) -> None: ...
        @overload
        def __setitem__(
            self,
            key: tuple[EllipsisType, IntLike] | tuple[AxisIndex, AxisIndex, IntLike] | tuple[IntLike, IntLike, IntLike],
            value: Field2DArrT | RowArrayT | CoordT,
        ) -> None: ...
        def __setitem__(self, key: Any, value: Any) -> None: ...

    class _RectIndexMixin[PointT, CoordT]:
        """Static typing mixin for Rect and IntRect indexing.
        PointT: Corner point type returned when indexing row 0 (p0) or 1 (p1) (Point | IntPoint).
        CoordT: Scalar coordinate type returned when indexing (corner, axis) (float | int).
        """

        @overload
        def __getitem__(self, key: tuple[IntLike, IntLike]) -> CoordT: ...  # type: ignore
        @overload
        def __getitem__(self, key: IntLike) -> PointT: ...
        @overload
        def __getitem__(self, key: Any) -> np.ndarray[Any, Any]: ...
        def __getitem__(self, key: Any) -> Any: ...

    class _RectSetOpsMixin[IntOtherT, FloatOtherT, FloatSelfT]:
        """Static typing mixin for Rect and IntRect intersection (&) and union (|)."""

        @overload
        def __and__(self, other: IntOtherT) -> Self: ...
        @overload
        def __and__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __and__(self, other: Any) -> Any: ...

        @overload
        def __rand__(self, other: IntOtherT) -> Self: ...
        @overload
        def __rand__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __rand__(self, other: Any) -> Any: ...

        @overload
        def __or__(self, other: IntOtherT) -> Self: ...
        @overload
        def __or__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __or__(self, other: Any) -> Any: ...

        @overload
        def __ror__(self, other: IntOtherT) -> Self: ...
        @overload
        def __ror__(self, other: FloatOtherT) -> FloatSelfT: ...
        def __ror__(self, other: Any) -> Any: ...

else:

    class _NoOpTypingMixin:
        def __class_getitem__(cls, params: Any) -> type[Self]:
            return cls

    class _GeomOpsMixin(_NoOpTypingMixin):
        pass

    class _ImmutableOpsMixin:
        pass

    class _MutableInPlaceOpsMixin(_NoOpTypingMixin):
        pass

    class _FloatOpsMixin(_NoOpTypingMixin):
        pass

    class _IntOpsMixin(_NoOpTypingMixin):
        pass

    class _PointIndexMixin(_NoOpTypingMixin):
        pass

    class _PointArrayMixin(_NoOpTypingMixin):
        pass

    class _PointMapMixin(_NoOpTypingMixin):
        pass

    class _RectIndexMixin(_NoOpTypingMixin):
        pass

    class _RectSetOpsMixin(_NoOpTypingMixin):
        pass


class _GenericArrayMixin:
    """Ensure Generic.__class_getitem__ takes precedence over np.ndarray.__class_getitem__."""

    def __class_getitem__(cls, params: Any) -> Any:
        return GenericAlias(cls, params)


_DTYPE_ORDER: dict[np.dtype[Any], int] = {
    np.dtype(np.int64): 0,
    np.dtype(np.float32): 1,
    np.dtype(np.float64): 2,
}


def maximal_dtype(dtypes: Iterable[npt.DTypeLike], default: np.dtype[Any] | None) -> np.dtype[Any]:
    """Return the highest encompassing dtype among (np.int64 < np.float32 < np.float64) from an iterable of dtypes."""
    return max(
        (_normalize_dtype(dt) for dt in dtypes),
        default=if_none(default, np.dtype(np.int64)),
        key=_DTYPE_ORDER.__getitem__,
    )


def _normalize_dtype(dtype: npt.DTypeLike) -> np.dtype[Any]:
    """Map any NumPy dtype-like to the supported hierarchy (np.int64 < np.float32 < np.float64)."""
    dt = np.dtype(dtype)
    if dt in _DTYPE_ORDER:
        return dt
    if np.issubdtype(dt, np.integer):
        return np.dtype(np.int64)
    if np.issubdtype(dt, np.floating):
        return np.dtype(np.float32) if dt.itemsize <= 4 else np.dtype(np.float64)
    return np.dtype(np.float64)


def minimal_dtype(obj: Any, min_dtype: np.dtype[Any] | None = None) -> np.dtype[Any]:
    """Return the highest encompassing dtype among (np.int64 < np.float32 < np.float64) needed to encode `obj`.

    `min_dtype` sets both the lower bound and the default floating precision for pure Python literals.
    """
    min_dtype_ = if_none(min_dtype, np.dtype(np.int64))

    def ensure_min_dtype(candidate: npt.DTypeLike) -> np.dtype[Any]:
        return maximal_dtype((candidate, min_dtype_), default=min_dtype_)

    default_float = ensure_min_dtype(min_dtype_ if np.issubdtype(min_dtype_, np.floating) else np.dtype(np.float64))

    match obj:
        case np.dtype():
            return ensure_min_dtype(obj)

        case _BasePoint() | _BasePointArray() | _BasePointMap() | _BaseRect():
            if np.issubdtype(obj._DTYPE, np.floating) and np.all(np.equal(np.mod(obj.view(np.ndarray), 1), 0)):
                return min_dtype_
            return ensure_min_dtype(obj._DTYPE)

        case np.ndarray():
            if np.issubdtype(obj.dtype, np.floating) and np.all(np.equal(np.mod(obj, 1), 0)):
                return min_dtype_
            return ensure_min_dtype(obj.dtype)

        case np.floating() if float(obj).is_integer():
            return min_dtype_

        case np.integer() | np.floating():
            return ensure_min_dtype(type(obj))

        case bool() | int():
            return min_dtype_

        case float():
            return min_dtype_ if obj.is_integer() else default_float

        case str():
            return default_float if ("." in obj or "e" in obj.lower()) else min_dtype_

        case Sequence():
            return maximal_dtype((minimal_dtype(item, min_dtype_) for item in obj), default=min_dtype_)

        case _:
            return min_dtype_


_SKIP_FILES = {os.path.realpath(__file__), __file__}


class _forward_warnings:
    """Capture NumPy C-level warnings and re-emit them pointing to the first caller outside this module."""

    def __enter__(self) -> Self:
        self._cm = warnings.catch_warnings(record=True)
        self._caught = self._cm.__enter__()
        warnings.simplefilter("always", RuntimeWarning)
        return self

    def __exit__(self, *args: Any) -> None:
        self._cm.__exit__(*args)
        if not self._caught:
            return
        frame = sys._getframe(1)
        stacklevel = 2
        while frame.f_back is not None and os.path.realpath(frame.f_code.co_filename) in _SKIP_FILES:
            frame = frame.f_back
            stacklevel += 1
        for w in self._caught:
            warnings.warn(w.message, w.category, stacklevel=stacklevel)


_RISKY_UFUNCS = frozenset(
    {
        np.true_divide,
        np.floor_divide,
        np.remainder,
        np.mod,
        np.fmod,
        np.divmod,
        np.power,
        np.sqrt,
        np.log,
        np.log2,
        np.log10,
    }
)
_NO_WARN_CTX = nullcontext()


#######################################################
#    === POINTS: _BasePoint, Point, IntPoint) ===
#######################################################

type _PointInputs = "FloatPairTuple | FloatPair | IntPairTuple | IntPair | str | npt.NDArray"


class _BasePoint[DTypeT: np.floating[Any] | np.integer[Any], ItemT: float | int](
    _GenericArrayMixin, np.ndarray[tuple[Literal[2]], np.dtype[DTypeT]]
):
    """Base immutable 2D point class parameterized by NumPy scalar dtype."""

    _DTYPE: ClassVar[np.dtype[Any]]

    @classmethod
    def _ITEM_TYPE(cls) -> type[ItemT]:
        raise NotImplementedError

    @classmethod
    @functools.cache
    def origin(cls) -> Self:
        raise NotImplementedError

    @overload
    def __new__(cls, y: _PointInputs | Self, /) -> Self: ...
    @overload
    def __new__(cls, y: float, x: float, /) -> Self: ...
    def __new__(cls, y: _PointInputs | Self | float, x: float | None = None) -> Self:
        if x is None:
            return cls.as_point(y, copy=True)  # type: ignore
        if not np.isscalar(y) or not np.isscalar(x):
            raise TypeError("If a second argument is provided to Point(y, x), both arguments must be scalars")
        arr = np.array((cls._as_item(y), cls._as_item(x)), dtype=cls._DTYPE)
        arr.flags.writeable = False
        return arr.view(cls)

    @classmethod
    def by_dtype(cls, dtype: npt.DTypeLike) -> type[_BasePoint[Any, Any]]:
        dt = np.dtype(dtype)
        return IntPoint if np.issubdtype(dt, np.integer) else Point

    @overload
    @classmethod
    def as_point(cls, s: _PointInputs | Self, copy: bool = False, *, allow_scalar: bool = False) -> Self: ...
    @overload
    @classmethod
    def as_point(cls, s: _PointInputs | Self | float, copy: bool = False, *, allow_scalar: Literal[True]) -> Self: ...
    @classmethod
    def as_point(cls, s: Any, copy: bool = False, *, allow_scalar: bool = False) -> Self:
        if isinstance(s, cls) and not copy:
            return s
        if allow_scalar and np.isscalar(s) and not isinstance(s, (str, bytes, bool)):
            y = x = cls._as_item(s)
        elif isinstance(s, str):
            try:
                s = s.strip("()")
                y_str, x_str = s.split(",")
                y, x = cls._as_item(y_str), cls._as_item(x_str)
            except (ValueError, TypeError):
                raise TypeError(f"Invalid 2d point string: {s}") from None
        elif isinstance(s, (tuple, list)) and len(s) == 2 and all(np.isscalar(_) for _ in s):
            y, x = cls._as_item(s[0]), cls._as_item(s[1])
        elif isinstance(s, np.ndarray) and s.shape == (2,):
            arr = s.astype(cls._DTYPE, copy=True)
            arr.flags.writeable = False
            return arr.view(cls)
        else:
            raise TypeError(f"Invalid 2d point: {s}")
        arr = np.array([y, x], dtype=cls._DTYPE)
        arr.flags.writeable = False
        return arr.view(cls)

    @classmethod
    def _as_item(cls, item: Any) -> ItemT:
        return cls._ITEM_TYPE()(item)

    @classmethod
    def _wrap_as_point(cls, arr: np.ndarray) -> Self:
        with _forward_warnings():
            pt = arr.astype(cls._DTYPE, copy=False)
        if pt is not arr:
            pt.flags.writeable = False
        return pt.view(cls)

    @classmethod
    def _wrap_ufunc_result(cls, res: Any) -> Any:
        # Promote to float Point if ufunc produced floats or if called on float Point
        if isinstance(res, np.ndarray) and res.shape == (2,) and np.issubdtype(res.dtype, np.number):
            if np.issubdtype(res.dtype, np.floating):
                return Point._wrap_as_point(res)
            return cls._wrap_as_point(res)
        return res

    def __array_finalize__(self, obj):
        if obj is not None and np.shares_memory(self, obj):
            self.flags.writeable = False

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if any(isinstance(item, (_BasePointArray, _BasePointMap)) for item in inputs):
            return NotImplemented  # Defer to PointArray/PointMap.__array_ufunc__
        if "out" in kwargs:
            raise TypeError("Point objects are immutable and do not support in-place operations ('out' parameter)")

        args = []
        for item in inputs:
            if isinstance(item, _BasePoint):
                args.append(item.view(np.ndarray))
            elif isinstance(item, np.ndarray) or (np.isscalar(item) and not isinstance(item, str)):
                args.append(item)
            else:
                dt = minimal_dtype(item)
                pt_cls = _BasePoint.by_dtype(dt)
                args.append(pt_cls.as_point(item, copy=False).view(np.ndarray))

        with _forward_warnings() if ufunc in _RISKY_UFUNCS else _NO_WARN_CTX:
            result = getattr(ufunc, method)(*args, **kwargs)

        if result is NotImplemented:
            return NotImplemented
        if isinstance(result, tuple):
            return tuple(self._wrap_ufunc_result(x) for x in result)
        return self._wrap_ufunc_result(result)

    def copy(self, order: Literal["C", "F", "A", "K"] | None = None) -> np.ndarray[Any, np.dtype[DTypeT]]:
        return self.view(np.ndarray).copy(order=order)

    if not TYPE_CHECKING:

        def __getitem__(self, key):
            result = super().__getitem__(key)
            if isinstance(result, _BasePoint) and result.shape != (2,):
                if result.ndim == 2 and result.shape[1] == 2:
                    arr_cls = _BasePointArray.by_dtype(self._DTYPE)
                    return result.view(np.ndarray).copy().view(arr_cls)
                if result.ndim == 3 and result.shape[2] == 2:
                    map_cls = _BasePointMap.by_dtype(self._DTYPE)
                    return result.view(np.ndarray).copy().view(map_cls)
                return result.view(np.ndarray)
            return result

    def __eq__(self, other: object) -> bool:
        if np.isscalar(other) and not isinstance(other, str):
            return False
        try:
            other_pt = other if isinstance(other, _BasePoint) else Point.as_point(other)  # type: ignore
            return bool(np.allclose(self.view(np.ndarray), other_pt.view(np.ndarray)))
        except (ValueError, TypeError):
            return False

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:  # type: ignore
        arr = self.view(np.ndarray)
        return hash((float(arr[0]), float(arr[1])))

    def is_nan(self) -> bool:
        arr = self.view(np.ndarray)
        return bool(np.isnan(arr).any())

    def as_int(self) -> IntPoint:
        """Convert the point to an IntPoint by rounding the coordinates."""
        arr = self.view(np.ndarray)
        return IntPoint(round(float(arr[0])), round(float(arr[1])))

    def ceil(self) -> IntPoint:
        if isinstance(self, IntPoint):
            return self
        arr = np.ceil(self.view(np.ndarray))
        return IntPoint._wrap_as_point(arr)

    def floor(self) -> IntPoint:
        if isinstance(self, IntPoint):
            return self
        arr = np.floor(self.view(np.ndarray))
        return IntPoint._wrap_as_point(arr)

    @overload
    def round(self, decimals: Literal[0] = 0, out: None = None) -> IntPoint: ...
    @overload
    def round(self, decimals: int, out: None = None) -> Self: ...
    def round(self, decimals: int = 0, out: Any = None) -> Any:  # type: ignore[override]
        if out is not None:
            raise TypeError("Point objects are immutable and do not support 'out'")
        if np.issubdtype(self.dtype, np.integer):
            return self
        arr = self.view(np.ndarray).round(decimals=decimals)
        return IntPoint._wrap_as_point(arr) if decimals <= 0 else self._wrap_as_point(arr)

    def as_float(self) -> Point:
        return Point._wrap_as_point(self)

    @property
    def y(self) -> ItemT:
        """The y-coordinate of the point."""
        return self._as_item(self.view(np.ndarray)[0])

    @property
    def x(self) -> ItemT:
        """The x-coordinate of the point."""
        return self._as_item(self.view(np.ndarray)[1])

    @property
    def tuple(self) -> tuple[ItemT, ItemT]:
        p = self.view(np.ndarray)
        return (self._as_item(p[0]), self._as_item(p[1]))

    @property
    def xy(self) -> tuple[ItemT, ItemT]:
        p = self.view(np.ndarray)
        return (self._as_item(p[1]), self._as_item(p[0]))

    @property
    def ndarray(self) -> np.ndarray[tuple[Literal[2]], np.dtype[DTypeT]]:
        return self.view(np.ndarray)

    @property
    def norm(self) -> float:
        arr = self.view(np.ndarray)
        return math.hypot(float(arr[0]), float(arr[1]))

    @property
    def sqr_norm(self) -> float:
        arr = self.view(np.ndarray)
        return float(arr[0]) ** 2 + float(arr[1]) ** 2

    @property
    def angle(self) -> float:
        arr = self.view(np.ndarray)
        return math.atan2(float(arr[0]), float(arr[1]))

    def normalized(self) -> Point:
        n = self.norm
        if self.is_nan():
            return self.as_float()
        return Point.origin() if n == 0 else (self / n).view(Point)

    def rotate(self, angle: float, mode: Literal["deg", "rad"] = "rad") -> Point:
        angle_rad = math.radians(angle) if mode == "deg" else angle
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        y, x = self.view(np.ndarray)
        return Point(y * cos_a - x * sin_a, y * sin_a + x * cos_a)

    def rot90(self) -> Self:
        y, x = self.view(np.ndarray)
        return type(self)(-x, y)

    @overload
    def distance(self, other: AnyPointLikeStrict) -> float: ...  # type: ignore
    @overload
    def distance(self, other: PointArrayLike) -> Float1DArray: ...
    def distance(self, other: PointArrayLike) -> float | Float1DArray:
        try:
            other_pt = Point.as_point(other, copy=False).view(np.ndarray)  # type: ignore
            diff = other_pt - self.view(np.ndarray)
            return float(np.hypot(diff[0], diff[1]))
        except (ValueError, TypeError):
            try:
                other_arr = PointArray.as_array(other, copy=False).view(np.ndarray)
                diff = other_arr - self.view(np.ndarray)
                return np.hypot(diff[:, 0], diff[:, 1])
            except (ValueError, TypeError):
                raise TypeError("distance() expects a PointLike or PointArrayLike input")

    ############################
    ##   Pydantic integration ##
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        from pydantic_core import core_schema

        def validate(value: Any) -> Self:
            if isinstance(value, cls):
                return value
            try:
                return cls.as_point(value, copy=True)
            except TypeError as e:  # Cast TypeError to ValueError for Pydantic compatibility
                raise ValueError(str(e)) from e

        item_schema = core_schema.float_schema() if np.issubdtype(cls._DTYPE, np.floating) else core_schema.int_schema()
        point_schema = core_schema.tuple_schema([item_schema, item_schema])
        py_schema = core_schema.no_info_plain_validator_function(validate)

        return core_schema.json_or_python_schema(
            json_schema=core_schema.no_info_after_validator_function(
                validate,
                core_schema.union_schema([point_schema, core_schema.str_schema()]),
            ),
            python_schema=py_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda pt: pt.tuple,
                return_schema=point_schema,
            ),
        )


class Point(
    _ImmutableOpsMixin,
    _GeomOpsMixin[
        "Point",
        "Point",
        "Rect",
        "Rect",
        "PointArray[Any]",
        "PointArray[Any]",
        "PointLike | float",
        "PointLike | float",
    ],
    _PointIndexMixin[
        float,
        Float1DArray,
        "PointArray[Literal[1]]",
        Float2DArray[Literal[1, 2], Literal[1, 2]],
        "PointMap[Literal[1], Literal[1]]",
    ],
    _BasePoint[np.float64, float],
):
    """Immutable 2D floating-point Point (y, x)."""

    _DTYPE = np.dtype(np.float64)

    if TYPE_CHECKING:

        @overload
        def __new__(cls, y: PointLike) -> Point: ...
        @overload
        def __new__(cls, y: float, x: float) -> Point: ...
        def __new__(cls, y: Any, x: Any = None) -> Point: ...

        @overload
        @classmethod
        def as_point(cls, s: PointLike, copy: bool = False, *, allow_scalar: bool = False) -> Self: ...
        @overload
        @classmethod
        def as_point(cls, s: PointLike | float, copy: bool = False, *, allow_scalar: Literal[True]) -> Self: ...
        @classmethod
        def as_point(cls, s: Any, copy: bool = False, *, allow_scalar: bool = False) -> Self: ...

    @classmethod
    def _ITEM_TYPE(cls) -> type[float]:
        return float

    @classmethod
    @functools.cache
    def origin(cls) -> Point:
        return cls(0.0, 0.0)

    @classmethod
    @functools.cache
    def invalid(cls) -> Point:
        return cls(np.nan, np.nan)

    def __str__(self) -> str:
        return f"({self.y:.1f}, {self.x:.1f})"

    def __repr__(self) -> str:
        return f"Point(y={self.y:.1f}, x={self.x:.1f})"

    def as_float(self) -> Point:
        return self

    def clip_to(self, rect: RectLike) -> Point:
        r = Rect.as_rect(rect)
        return Point(min(max(self.y, r.top), r.bottom), min(max(self.x, r.left), r.right))

    def cross(self, other: PointLike, normalize: bool = False) -> float:
        other_pt = Point.as_point(other)
        p = self.normalized() if normalize else self
        if normalize:
            other_pt = other_pt.normalized()
        return p.x * other_pt.y - p.y * other_pt.x

    def point_dot(self, other: PointLike, normalize: bool = False) -> float:
        other_pt = Point.as_point(other)
        p = self.normalized() if normalize else self
        if normalize:
            other_pt = other_pt.normalized()
        return p.x * other_pt.x + p.y * other_pt.y


class IntPoint(
    _ImmutableOpsMixin,
    _GeomOpsMixin[
        "IntPoint",
        "Point",
        "IntRect",
        "Rect",
        "IntPointArray[Any]",
        "PointArray[Any]",
        "IntPointLikeStrict | int",
        "PointLike | float",
    ],
    _PointIndexMixin[
        int,
        Int1DArray,
        "IntPointArray[Literal[1]]",
        Int2DArray[Literal[1, 2], Literal[1, 2]],
        "IntPointMap[Literal[1], Literal[1]]",
    ],
    _BasePoint[np.int64, int],
):
    """Immutable 2D integer Point (y, x)."""

    _DTYPE = np.dtype(np.int64)

    if TYPE_CHECKING:

        @overload
        def __new__(cls, y: IntPointLike) -> IntPoint: ...
        @overload
        def __new__(cls, y: int | np.integer[Any], x: int | np.integer[Any]) -> IntPoint: ...
        def __new__(cls, y: Any, x: Any = None) -> IntPoint: ...

    @classmethod
    def _ITEM_TYPE(cls) -> type[int]:
        return int

    @classmethod
    @functools.cache
    def origin(cls) -> IntPoint:
        return cls(0, 0)

    @overload
    @classmethod
    def as_point(cls, s: IntPointLike, copy: bool = False, *, allow_scalar: bool = False) -> Self: ...
    @overload
    @classmethod
    def as_point(
        cls, s: IntPointLike | int | np.integer[Any], copy: bool = False, *, allow_scalar: Literal[True]
    ) -> Self: ...
    @classmethod
    def as_point(cls, s: Any, copy: bool = False, *, allow_scalar: bool = False) -> Self:  # type: ignore[override]
        if np.issubdtype(minimal_dtype(s), np.floating):
            raise TypeError("Non-integer values cannot be cast losslessly to IntPoint")
        return super().as_point(s, copy=copy, allow_scalar=allow_scalar)

    def as_int(self) -> IntPoint:
        return self

    def __str__(self) -> str:
        return f"({self.y}, {self.x})"

    def __repr__(self) -> str:
        return f"IntPoint(y={self.y}, x={self.x})"

    def rot90(self) -> IntPoint:
        return IntPoint(-self.x, self.y)


as_point = Point.as_point
as_int_point = IntPoint.as_point


#############################################################################
#    === POINT ARRAYS: _BasePointArray, PointArray, IntPointArray ===
#############################################################################
class _BasePointArray[
    N: int,
    DTypeT: np.floating[Any] | np.integer[Any],
    PointT: _BasePoint[Any, Any],
](_GenericArrayMixin, np.ndarray[tuple[N, Literal[2]], np.dtype[DTypeT]]):
    """Base 2D point array parameterized by length N, NumPy dtype, and Point subclass."""

    _DTYPE: ClassVar[np.dtype[Any]]
    _POINT_CLS: ClassVar[type[_BasePoint[Any, Any]]]

    def __new__(cls, points: Any, copy: bool = True) -> Self:
        return cls.as_array(points, copy=copy)

    @classmethod
    def empty(cls) -> Self:
        return np.empty((0, 2), dtype=cls._DTYPE).view(cls)

    @classmethod
    def zeros(cls, n: int) -> Self:
        return np.zeros((n, 2), dtype=cls._DTYPE).view(cls)

    @classmethod
    def by_dtype(cls, dtype: npt.DTypeLike) -> type[_BasePointArray[Any, Any, Any]]:
        return IntPointArray if np.issubdtype(np.dtype(dtype), np.integer) else PointArray

    @classmethod
    def as_array(cls, s: Any, copy: bool = False) -> Self:
        if type(s) is cls and not copy and s.flags.writeable:
            return s
        if (
            type(s) is np.ndarray
            and s.ndim == 2
            and s.shape[1] == 2
            and s.dtype == cls._DTYPE
            and not copy
            and s.flags.writeable
        ):
            return s.view(cls)

        if isinstance(s, cls):
            out = s.astype(cls._DTYPE, copy=copy)
        elif isinstance(s, np.ndarray):
            if s.ndim == 2 and s.shape[1] == 2:
                out = s.astype(cls._DTYPE, copy=copy)
            elif s.shape == (2,):
                out = s.astype(cls._DTYPE, copy=True).reshape(1, 2)
            elif s.size == 0:
                out = np.empty((0, 2), dtype=cls._DTYPE)
            else:
                raise ValueError(f"Expected ndarray of shape (N, 2), got {s.shape}")

        elif isinstance(s, (_BasePoint, str)) or (
            isinstance(s, tuple) and len(s) == 2 and all(np.isscalar(_) for _ in s)
        ):
            pt = cls._POINT_CLS.as_point(s, copy=False).view(np.ndarray)
            out = pt.reshape(1, 2)

        elif isinstance(s, Sequence):
            if len(s) == 0:
                return np.empty((0, 2), dtype=cls._DTYPE).view(cls)
            rows = [cls._POINT_CLS.as_point(item, copy=False).view(np.ndarray) for item in s]
            out = np.vstack(rows).astype(cls._DTYPE, copy=False)
        else:
            raise TypeError(f"Invalid PointArray input: {s}")

        if not out.flags.writeable or copy:
            out = out.copy()
            out.flags.writeable = True
        return out.view(cls)

    @classmethod
    def _wrap_ufunc_result(cls, res: Any) -> Any:
        if type(res) is np.ndarray and np.issubdtype(res.dtype, np.number):
            if res.dtype == cls._DTYPE:
                if res.ndim == 2 and res.shape[1] == 2:
                    return res.view(cls)
                if res.shape == (2,):
                    return cls._POINT_CLS._wrap_as_point(res)
            target_dtype = minimal_dtype(res.dtype, cls._DTYPE)
            if res.ndim == 2 and res.shape[1] == 2:
                target_cls = cls.by_dtype(target_dtype)
                return res.astype(target_cls._DTYPE, copy=False).view(target_cls)
            if res.shape == (2,):
                target_pt = _BasePoint.by_dtype(target_dtype)
                return target_pt._wrap_as_point(res)
        return res

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if (
            any(isinstance(x, _BasePointMap) for x in inputs)
            or not isinstance(self, _BaseRect)
            and any(isinstance(x, _BaseRect) for x in inputs)
        ):
            return NotImplemented

        args = []
        for x in inputs:
            if isinstance(x, (_BasePointArray, _BasePoint)):
                args.append(x.view(np.ndarray))
            elif isinstance(x, np.ndarray) or (np.isscalar(x) and not isinstance(x, str)):
                args.append(x)
            else:
                dt = minimal_dtype(x)
                pt_cls = _BasePoint.by_dtype(dt)
                ar_cls = _BasePointArray.by_dtype(dt)
                try:
                    args.append(pt_cls.as_point(x, copy=False).view(np.ndarray))
                except (ValueError, TypeError):
                    try:
                        args.append(ar_cls.as_array(x, copy=False).view(np.ndarray))
                    except (ValueError, TypeError):
                        args.append(x)

        if "out" in kwargs:
            kwargs["out"] = tuple(
                x.view(np.ndarray) if isinstance(x, (_BasePointArray, _BasePoint)) else x for x in kwargs["out"]
            )

        with _forward_warnings() if ufunc in _RISKY_UFUNCS else _NO_WARN_CTX:
            result = getattr(ufunc, method)(*args, **kwargs)

        if result is NotImplemented:
            return NotImplemented
        if isinstance(result, tuple):
            return tuple(self._wrap_ufunc_result(x) for x in result)
        return self._wrap_ufunc_result(result)

    if not TYPE_CHECKING:

        def __getitem__(self, key):
            result = super().__getitem__(key)
            if not isinstance(result, np.ndarray):
                return result

            dims = tuple(k for k in (key if isinstance(key, tuple) else (key,)) if k is not None)  # Remove 'None' dims
            is_row_only = (
                len(dims) <= 1  # Coordinate axis (axis 1) is not indexed (e.g., pts[0], pts[1:3], pts[mask])
                or dims[-1] is ...  # Coordinate axis is preserved at the end via Ellipsis (e.g., pts[0, ...])
                or (isinstance(dims[-1], slice) and dims[-1] == slice(None))  # Coord axis is taken in full [:]
            )

            if is_row_only and result.shape == (2,):
                return self._POINT_CLS._wrap_as_point(result.copy())
            if isinstance(result, _BasePointArray):
                if is_row_only and result.ndim == 3 and result.shape[2] == 2:
                    map_cls = _BasePointMap.by_dtype(self._DTYPE)
                    return result.view(map_cls)
                if not is_row_only or result.ndim != 2 or result.shape[1] != 2:
                    return result.view(np.ndarray)
            return result

        def __setitem__(self, key, value):
            try:
                value = self.as_array(value, copy=False).view(np.ndarray)
            except (ValueError, TypeError):
                pass
            self.view(np.ndarray)[key] = value

    if TYPE_CHECKING:

        @overload
        def mean(self, axis: Literal[0, -2]) -> Point: ...
        @overload
        def mean(self, axis: Literal[1, -1]) -> np.ndarray[tuple[N], np.dtype[np.float64]]: ...
        @overload
        def mean(self, axis: None = None) -> np.floating[Any]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def mean(
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> np.ndarray[Any, np.dtype[np.float64]]: ...
        def mean(  # type: ignore[override]
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> Any: ...

        @overload
        def var(self, axis: Literal[0, -2]) -> Point: ...
        @overload
        def var(self, axis: Literal[1, -1]) -> np.ndarray[tuple[N], np.dtype[np.float64]]: ...
        @overload
        def var(self, axis: None = None) -> np.floating[Any]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def var(
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> np.ndarray[Any, np.dtype[np.float64]]: ...
        def var(  # type: ignore[override]
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> Any: ...

        @overload
        def std(self, axis: Literal[0, -2]) -> Point: ...
        @overload
        def std(self, axis: Literal[1, -1]) -> np.ndarray[tuple[N], np.dtype[np.float64]]: ...
        @overload
        def std(self, axis: None = None) -> np.floating[Any]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def std(
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> np.ndarray[Any, np.dtype[np.float64]]: ...
        def std(  # type: ignore[override]
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> Any: ...

        @overload
        def sum(self, axis: Literal[0, -2]) -> PointT: ...
        @overload
        def sum(self, axis: Literal[1, -1]) -> np.ndarray[tuple[N], np.dtype[DTypeT]]: ...
        @overload
        def sum(self, axis: None = None) -> DTypeT: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def sum(
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> np.ndarray[Any, np.dtype[DTypeT]]: ...
        def sum(  # type: ignore[override]
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> Any: ...

    else:

        def _reduce_points(
            self,
            method_name: str,
            axis: Any = None,
            *,
            out: Any = None,
            keepdims: bool = False,
            float_result: bool = False,
            **kwargs: Any,
        ) -> Any:
            kwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
            res = getattr(self.view(np.ndarray), method_name)(axis=axis, out=out, keepdims=keepdims, **kwargs)
            if out is None and not keepdims and axis in (0, -2) and isinstance(res, np.ndarray) and res.shape == (2,):
                pt_cls = Point if float_result else self._POINT_CLS
                return pt_cls._wrap_as_point(res)
            return res

        # fmt: off
        def mean(self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = np._NoValue) -> Any:
            return self._reduce_points("mean", axis=axis, dtype=dtype, out=out, keepdims=keepdims, float_result=True, where=where)

        def std(self, axis: Any = None, dtype: Any = None, out: Any = None, ddof: int = 0, keepdims: bool = False, *, where: Any = np._NoValue) -> Any:
            return self._reduce_points("std", axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, float_result=True, where=where)

        def var(self, axis: Any = None, dtype: Any = None, out: Any = None, ddof: int = 0, keepdims: bool = False, *, where: Any = np._NoValue) -> Any:
            return self._reduce_points("var", axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, float_result=True, where=where)

        def sum(self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, initial: Any = np._NoValue, *, where: Any = np._NoValue) -> Any:
            return self._reduce_points("sum", axis=axis, dtype=dtype, out=out, keepdims=keepdims, initial=initial, where=where)
        # fmt: on

    def __bool__(self) -> bool:
        return len(self) > 0

    @property
    def T(self) -> np.ndarray[tuple[Literal[2], N], np.dtype[DTypeT]]:  # type: ignore[override]
        return self.view(np.ndarray).T

    def transpose(self, *axes: Any) -> np.ndarray[Any, np.dtype[DTypeT]]:  # type: ignore[override]
        return self.view(np.ndarray).transpose(*axes)

    @property
    def y(self) -> np.ndarray[tuple[N], np.dtype[DTypeT]]:
        return self.view(np.ndarray)[:, 0]

    @property
    def x(self) -> np.ndarray[tuple[N], np.dtype[DTypeT]]:
        return self.view(np.ndarray)[:, 1]

    @property
    def ndarray(self) -> np.ndarray[tuple[N, Literal[2]], np.dtype[DTypeT]]:
        return self.view(np.ndarray)

    def __iter__(self) -> Iterator[PointT]:  # type: ignore
        for i in range(len(self)):
            yield self._POINT_CLS._wrap_as_point(self.view(np.ndarray)[i].copy())  # type: ignore

    def __str__(self) -> str:
        return f"[{', '.join(str(p) for p in self)}]"

    def has_nan(self) -> bool:
        return bool(np.isnan(self.view(np.ndarray)).any())

    def drop_nan(self) -> Self:
        """Return a copy/subset containing only points with finite (non-NaN) coordinates."""
        arr = self.view(np.ndarray)
        mask = ~np.isnan(arr).any(axis=1)
        return arr[mask].view(type(self))

    @overload
    def distance(self, other: AnyPointLikeStrict) -> Float1DArray[N]: ...
    @overload
    def distance(self, other: PointArrayLikeStrict) -> FloatPairArray[N]: ...
    def distance(self, other: PointArrayLike) -> Float1DArray[N] | FloatPairArray[N]:
        """
        Compute the Euclidean distance from each point in this array to `other`.

        Returns
        -------
        np.ndarray
            The distance(s) between the points. The shape of the returned array depends on the input:
            - If `other` is a single point, the result is a 1D array of shape (N,).
            - If `other` is a PointArray of the same length, the result is a 2D array of shape (N, 2).
        """
        try:
            other_pt = Point.as_point(other, copy=False).view(np.ndarray)  # type: ignore
            diff = self.view(np.ndarray) - other_pt
            return np.hypot(diff[:, 0], diff[:, 1])
        except (ValueError, TypeError):
            try:
                other_arr = PointArray.as_array(other, copy=False).view(np.ndarray)
                diff = self.view(np.ndarray)[:, np.newaxis, :] - other_arr[np.newaxis, :, :]
                return np.hypot(diff[..., 0], diff[..., 1])
            except (ValueError, TypeError):
                raise TypeError("distance() expects a PointLike or PointArrayLike input")

    @overload
    def distance_matrix(self, other: PointArrayLike) -> Float2DArray[N, Any]: ...
    @overload
    def distance_matrix(self, other: None = None) -> Float2DArray[N, N]: ...
    def distance_matrix(self, other: PointArrayLike | None = None) -> Float2DArray[N, Any] | Float2DArray[N, N]:
        """
        Compute the pairwise Euclidean distance matrix between points in this array and `other`.

        Returns
        -------
        np.ndarray
            A 2D array of shape (N, M) where N is the number of points in this array and M is the number of points in `other`.
            If `other` is None, computes the distance matrix within this array (shape (N, N)).
        """
        arr = self.view(np.ndarray)
        if other is None:
            arr = self.view(np.ndarray)
            dist_matrix = np.zeros((len(arr), len(arr)), dtype=np.float64)
            triu_idxs = np.triu_indices(len(arr), k=1)  # Compute on triu of the distance matrix
            diff = arr[triu_idxs[0]] - arr[triu_idxs[1]]
            dist_matrix[triu_idxs] = np.hypot(diff[:, 0], diff[:, 1])
            dist_matrix += dist_matrix.T  # Fill in the lower triangle
            return dist_matrix  # type: ignore
        else:
            other_arr = PointArray.as_array(other, copy=False).view(np.ndarray)
            return np.hypot(arr[:, np.newaxis, 0] - other_arr[:, 0], arr[:, np.newaxis, 1] - other_arr[:, 1])

    def angle(self) -> Float1DArray[N]:
        arr = self.view(np.ndarray)
        return np.arctan2(arr[:, 0], arr[:, 1])

    @property
    def norm(self) -> Float1DArray[N]:
        arr = self.view(np.ndarray)
        return np.hypot(arr[:, 0], arr[:, 1])

    @property
    def sqr_norm(self) -> Float1DArray[N]:
        arr = self.view(np.ndarray)
        return arr[:, 0] ** 2 + arr[:, 1] ** 2

    def normalized(self) -> PointArray[N]:
        src = self.view(np.ndarray)
        n = np.hypot(src[:, 0], src[:, 1])
        nonzero = n > 0
        out = src.astype(np.float64, copy=True)
        out[nonzero] /= n[nonzero, np.newaxis]
        return out.view(PointArray)

    @overload
    def round(self, decimals: Literal[0] = 0, out: None = None) -> IntPointArray[N]: ...
    @overload
    def round(self, decimals: int, out: None = None) -> Self: ...
    @overload
    def round[T: npt.NDArray[Any]](self, decimals: int = 0, *, out: T) -> T: ...
    @overload
    def round[T: npt.NDArray[Any]](self, decimals: int, out: T) -> T: ...
    def round(self, decimals: int = 0, out: Any = None) -> Any:  # type: ignore[override]
        if out is not None:
            out_arr = out.view(np.ndarray) if isinstance(out, np.ndarray) else out
            np.round(self.view(np.ndarray), decimals=decimals, out=out_arr)
            return out
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.copy().view(IntPointArray)
        with _forward_warnings():
            r = np.round(self.view(np.ndarray), decimals=decimals)
            if decimals <= 0:
                return r.astype(np.int64).view(IntPointArray)
            return r.astype(self._DTYPE).view(type(self))

    def ceil(self) -> IntPointArray[N]:
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.copy().view(IntPointArray)
        with _forward_warnings():
            return np.ceil(self.view(np.ndarray)).astype(np.int64).view(IntPointArray)

    def floor(self) -> IntPointArray[N]:
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.copy().view(IntPointArray)
        with _forward_warnings():
            return np.floor(self.view(np.ndarray)).astype(np.int64).view(IntPointArray)

    def as_int(self) -> _BasePointArray[N, np.int64, IntPoint]:
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.view(IntPointArray)
        with _forward_warnings():
            return np.rint(self.view(np.ndarray)).astype(np.int64).view(IntPointArray)

    def as_float(self) -> _BasePointArray[N, np.float64, Point]:
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.view(np.ndarray).astype(np.float64, copy=True).view(PointArray)
        return self.view(np.ndarray).astype(np.float64, copy=True).view(PointArray)

    def concat(self, *others: PointArrayLike) -> _BasePointArray[Any, Any, Any]:
        if len(others) == 0:
            return self.copy().view(type(self))
        return type(self).concatenate((self, *others))

    def diff(self, n: int = 1) -> Self:
        arr = self.view(np.ndarray)
        if n < 1:
            raise ValueError(f"Invalid n {n} for diff()")
        diffed = np.diff(arr, n=n, axis=0)
        return diffed.view(type(self))

    @classmethod
    def concatenate(cls, arrays: Iterable[PointArrayLike]) -> _BasePointArray[Any, Any, Any]:
        items = list(arrays)
        if len(items) == 0:
            return cls.empty()
        target_dtype = maximal_dtype((minimal_dtype(item, cls._DTYPE) for item in items), default=cls._DTYPE)
        target_cls = cls.by_dtype(target_dtype)
        parts = [target_cls.as_array(item, copy=False).view(np.ndarray) for item in items]
        return np.concatenate(parts, axis=0).view(target_cls)

    ##############################
    ##   Pydantic integration ##
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        from pydantic_core import core_schema

        def validate(value: Any) -> Self:
            if isinstance(value, cls):
                return value
            try:
                return cls.as_array(value, copy=True)
            except TypeError as e:  # Cast TypeError to ValueError for Pydantic compatibility
                raise ValueError(str(e)) from e

        item_schema = core_schema.float_schema() if np.issubdtype(cls._DTYPE, np.floating) else core_schema.int_schema()
        point_schema = core_schema.list_schema(item_schema, min_length=2, max_length=2)
        array_schema = core_schema.list_schema(point_schema)
        py_schema = core_schema.no_info_plain_validator_function(validate)

        return core_schema.json_or_python_schema(
            json_schema=core_schema.no_info_after_validator_function(validate, array_schema),
            python_schema=py_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda arr: arr.view(np.ndarray).tolist(),
                return_schema=array_schema,
            ),
        )


class PointArray[N: int](
    _MutableInPlaceOpsMixin["PointArrayLike | float", "PointArrayLike | float"],
    _GeomOpsMixin[
        "PointArray[N]",
        "PointArray[N]",
        Never,
        Never,
        "PointArray[N]",
        "PointArray[N]",
        "PointArrayLike | float",
        "PointArrayLike | float",
    ],
    _PointArrayMixin[
        Point,
        "PointArray[Any]",
        "PointLike",
        "PointArrayLike",
        float,
        Float1DArray,
        FloatPairArray,
        "PointMap[Any, Any]",
    ],
    _BasePointArray[N, np.float64, Point],
):
    """Mutable 2D floating-point array of shape (N, 2)."""

    _DTYPE = np.dtype(np.float64)
    _POINT_CLS = Point

    if TYPE_CHECKING:

        def concat(self, *others: PointArrayLike) -> PointArray[Any]: ...

        @classmethod
        def concatenate(cls, arrays: Iterable[PointArrayLike]) -> PointArray[Any]: ...


class IntPointArray[N: int](
    _MutableInPlaceOpsMixin["IntPointArrayLikeStrict | IntPointLikeStrict | int", Never],
    _GeomOpsMixin[
        "IntPointArray[N]",
        "PointArray[N]",
        Never,
        Never,
        "IntPointArray[N]",
        "PointArray[N]",
        "IntPointArrayLikeStrict | IntPointLikeStrict | int",
        "PointArrayLike | float",
    ],
    _PointArrayMixin[
        IntPoint,
        "IntPointArray[Any]",
        "IntPointLike",
        "IntPointArrayLike",
        int,
        Int1DArray,
        IntPairArray,
        "IntPointMap[Any, Any]",
    ],
    _BasePointArray[N, np.int64, IntPoint],
):
    """Mutable 2D integer array of shape (N, 2)."""

    _DTYPE = np.dtype(np.int64)
    _POINT_CLS = IntPoint

    @classmethod
    def as_array(cls, s: Any, copy: bool = False) -> Self:
        # Reject non-integer floats during implicit ufunc casting so IntPointArray + (0.5, 1.5) promotes to PointArray
        if isinstance(s, np.ndarray) and np.issubdtype(s.dtype, np.integer):
            return super().as_array(s, copy=copy)
        if np.issubdtype(minimal_dtype(s), np.floating):
            raise TypeError("Non-integer values cannot be cast losslessly to IntPointArray")
        return super().as_array(s, copy=copy)

    if TYPE_CHECKING:

        @overload
        def concat(self, *others: IntPointArrayLikeStrict | IntPointLikeStrict) -> IntPointArray[Any]: ...  # type: ignore
        @overload
        def concat(self, *others: PointArrayLike) -> PointArray[Any]: ...
        def concat(self, *others: Any) -> Any: ...

        @classmethod
        @overload
        def concatenate(cls, arrays: Iterable[IntPointArrayLikeStrict | IntPointLikeStrict]) -> IntPointArray[Any]: ...  # pyright: ignore[reportOverlappingOverload]
        @classmethod
        @overload
        def concatenate(cls, arrays: Iterable[PointArrayLike]) -> PointArray[Any]: ...
        @classmethod
        def concatenate(cls, arrays: Iterable[Any]) -> Any: ...

    else:

        def __setitem__(self, key, value):
            if np.issubdtype(minimal_dtype(value), np.floating):
                raise TypeError("Cannot assign non-integer values to IntPointArray")
            super().__setitem__(key, value)


as_points = PointArray.as_array
as_int_points = IntPointArray.as_array


#############################################################################
#    === POINT MAPS: _BasePointMap, PointMap, IntPointMap ===
#############################################################################
class _BasePointMap[
    H: int,
    W: int,
    DTypeT: np.floating[Any] | np.integer[Any],
    PointT: _BasePoint[Any, Any],
    ArrayPointT: _BasePointArray[Any, Any, Any],
](_GenericArrayMixin, np.ndarray[tuple[H, W, Literal[2]], np.dtype[DTypeT]]):
    """Mutable 2D vector field of shape (H, W, 2) parameterized by height H, width W, NumPy dtype, and Point subclass."""

    _DTYPE: ClassVar[np.dtype[Any]]
    _POINT_CLS: ClassVar[type[_BasePoint[Any, Any]]]
    _ARRAY_CLS: ClassVar[type[_BasePointArray[Any, Any, Any]]]

    def __new__(cls, points: Any, copy: bool = True) -> Self:
        return cls.as_map(points, copy=copy)

    @classmethod
    def by_dtype(cls, dtype: npt.DTypeLike) -> type[_BasePointMap[Any, Any, Any, Any, Any]]:
        dt = np.dtype(dtype)
        if dt == np.dtype(np.float32):
            return VectorMap
        else:
            return IntPointMap if np.issubdtype(dt, np.integer) else PointMap

    @classmethod
    def zeros(cls, shape: tuple[int, int] | IntPointLike) -> Self:
        h, w = IntPoint.as_point(shape, copy=False).tuple
        return np.zeros((h, w, 2), dtype=cls._DTYPE).view(cls)

    @classmethod
    def as_map(cls, s: Any, copy: bool = False) -> Self:
        if type(s) is cls and not copy and s.flags.writeable:
            return s
        if (
            type(s) is np.ndarray
            and s.ndim == 3
            and s.shape[2] == 2
            and s.dtype == cls._DTYPE
            and not copy
            and s.flags.writeable
        ):
            return s.view(cls)

        if isinstance(s, cls):
            out = s.astype(cls._DTYPE, copy=copy)
        elif isinstance(s, np.ndarray):
            if s.ndim == 3 and s.shape[2] == 2:
                out = s.astype(cls._DTYPE, copy=copy)
            elif s.ndim == 2 and s.shape[1] == 2:
                out = s[None].astype(cls._DTYPE, copy=True)
            elif s.size == 0 and s.ndim == 3 and s.shape[2] == 2:
                out = np.empty(s.shape, dtype=cls._DTYPE)
            else:
                raise ValueError(f"Expected ndarray of shape (H, W, 2), got {s.shape}")
        elif isinstance(s, Sequence) and not isinstance(s, str):
            if len(s) == 0:
                return np.empty((0, 0, 2), dtype=cls._DTYPE).view(cls)
            rows = [cls._ARRAY_CLS.as_array(row, copy=False).view(np.ndarray) for row in s]
            out = np.stack(rows, axis=0).astype(cls._DTYPE, copy=False)
        else:
            raise TypeError(f"Invalid PointMap input: {s}")

        if not out.flags.writeable or copy:
            out = out.copy()
            out.flags.writeable = True
        return out.view(cls)

    @classmethod
    def _wrap_ufunc_result(cls, res: Any) -> Any:
        if type(res) is np.ndarray and np.issubdtype(res.dtype, np.number):
            if res.dtype == cls._DTYPE:
                if res.ndim == 3 and res.shape[2] == 2:
                    return res.view(cls)
                if res.ndim == 2 and res.shape[1] == 2:
                    return res.view(cls._ARRAY_CLS)
                if res.shape == (2,):
                    return cls._POINT_CLS._wrap_as_point(res)
            target_dtype = minimal_dtype(res.dtype, cls._DTYPE)
            if res.ndim == 3 and res.shape[2] == 2:
                target_cls = cls.by_dtype(target_dtype)
                return res.astype(target_cls._DTYPE, copy=False).view(target_cls)
            if res.ndim == 2 and res.shape[1] == 2:
                target_arr = _BasePointArray.by_dtype(target_dtype)
                return res.astype(target_arr._DTYPE, copy=False).view(target_arr)
            if res.shape == (2,):
                target_pt = _BasePoint.by_dtype(target_dtype)
                return target_pt._wrap_as_point(res)
        return res

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        target_dtype = maximal_dtype((minimal_dtype(x, self._DTYPE) for x in inputs), default=self._DTYPE)

        args = []
        for x in inputs:
            if isinstance(x, (_BasePointMap, _BasePointArray, _BasePoint)):
                args.append(x.view(np.ndarray))
            elif isinstance(x, (int, float)) and not isinstance(x, bool):
                args.append(target_dtype.type(x) if target_dtype == np.dtype(np.float32) else x)
            elif isinstance(x, np.ndarray) or (np.isscalar(x) and not isinstance(x, str)):
                args.append(x)
            else:
                dt = minimal_dtype(x, self._DTYPE)
                pt_cls = _BasePoint.by_dtype(dt)
                ar_cls = _BasePointArray.by_dtype(dt)
                mp_cls = _BasePointMap.by_dtype(dt)
                try:
                    args.append(pt_cls.as_point(x, copy=False).view(np.ndarray).astype(dt, copy=False))
                except (ValueError, TypeError):
                    try:
                        args.append(ar_cls.as_array(x, copy=False).view(np.ndarray).astype(dt, copy=False))
                    except (ValueError, TypeError):
                        try:
                            args.append(mp_cls.as_map(x, copy=False).view(np.ndarray).astype(dt, copy=False))
                        except (ValueError, TypeError):
                            args.append(x)

        if "out" in kwargs:
            kwargs["out"] = tuple(
                x.view(np.ndarray) if isinstance(x, (_BasePointMap, _BasePointArray, _BasePoint)) else x
                for x in kwargs["out"]
            )

        with _forward_warnings() if ufunc in _RISKY_UFUNCS else _NO_WARN_CTX:
            result = getattr(ufunc, method)(*args, **kwargs)

        if result is NotImplemented:
            return NotImplemented
        if isinstance(result, tuple):
            return tuple(self._wrap_ufunc_result(x) for x in result)
        return self._wrap_ufunc_result(result)

    if not TYPE_CHECKING:

        def __getitem__(self, key):
            result = super().__getitem__(key)
            if not isinstance(result, np.ndarray):
                return result
            dims = tuple(k for k in (key if isinstance(key, tuple) else (key,)) if k is not None)  # Remove 'None' dims
            is_spatial_only = (
                len(dims) <= 2  # Coordinate axis (axis 2) is not indexed (e.g., pm[0], pm[0, 1], pm[:, :2])
                or dims[-1] is ...  # Coordinate axis is preserved at the end via Ellipsis (e.g., pm[0, ...])
                or (isinstance(dims[-1], slice) and dims[-1] == slice(None))  # Coord axis is taken in full [:]
            )

            if result.shape == (2,) and is_spatial_only:
                return self._POINT_CLS._wrap_as_point(result.copy())
            if result.ndim == 2 and result.shape[1] == 2 and is_spatial_only:
                return result.view(self._ARRAY_CLS)
            if isinstance(result, _BasePointMap) and (result.ndim != 3 or result.shape[2] != 2):
                return result.view(np.ndarray)
            return result

        def __setitem__(self, key, value):
            for converter in (self._POINT_CLS.as_point, self._ARRAY_CLS.as_array, self.as_map):
                try:
                    value = converter(value, copy=False).view(np.ndarray)
                    break
                except (ValueError, TypeError):
                    pass
            self.view(np.ndarray)[key] = value

    if TYPE_CHECKING:

        @overload
        def mean(self, axis: tuple[int, int]) -> Point: ...
        @overload
        def mean(self, axis: Literal[0, -3]) -> PointArray[W]: ...
        @overload
        def mean(self, axis: Literal[1, -2]) -> PointArray[H]: ...
        @overload
        def mean(self, axis: Literal[2, -1]) -> np.ndarray[tuple[H, W], np.dtype[np.floating[Any]]]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def mean(self, axis: None = None) -> np.floating[Any]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def mean(
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> np.ndarray[Any, np.dtype[np.floating[Any]]]: ...
        def mean(  # type: ignore[override]
            self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = ...
        ) -> Any: ...

        @overload
        def std(self, axis: tuple[int, int]) -> Point: ...
        @overload
        def std(self, axis: Literal[0, -3]) -> PointArray[W]: ...
        @overload
        def std(self, axis: Literal[1, -2]) -> PointArray[H]: ...
        @overload
        def std(self, axis: Literal[2, -1]) -> np.ndarray[tuple[H, W], np.dtype[np.floating[Any]]]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def std(self, axis: None = None) -> np.floating[Any]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def std(
            self,
            axis: Any = None,
            dtype: Any = None,
            out: Any = None,
            ddof: int = 0,
            keepdims: bool = False,
            *,
            where: Any = ...,
        ) -> np.ndarray[Any, np.dtype[np.floating[Any]]]: ...
        def std(  # type: ignore[override]
            self,
            axis: Any = None,
            dtype: Any = None,
            out: Any = None,
            ddof: int = 0,
            keepdims: bool = False,
            *,
            where: Any = ...,
        ) -> Any: ...

        @overload
        def var(self, axis: tuple[int, int]) -> Point: ...
        @overload
        def var(self, axis: Literal[0, -3]) -> PointArray[W]: ...
        @overload
        def var(self, axis: Literal[1, -2]) -> PointArray[H]: ...
        @overload
        def var(self, axis: Literal[2, -1]) -> np.ndarray[tuple[H, W], np.dtype[np.floating[Any]]]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def var(self, axis: None = None) -> np.floating[Any]: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def var(
            self,
            axis: Any = None,
            dtype: Any = None,
            out: Any = None,
            ddof: int = 0,
            keepdims: bool = False,
            *,
            where: Any = ...,
        ) -> np.ndarray[Any, np.dtype[np.floating[Any]]]: ...
        def var(  # type: ignore[override]
            self,
            axis: Any = None,
            dtype: Any = None,
            out: Any = None,
            ddof: int = 0,
            keepdims: bool = False,
            *,
            where: Any = ...,
        ) -> Any: ...

        @overload
        def sum(self, axis: tuple[int, int]) -> PointT: ...
        @overload
        def sum(self, axis: Literal[0, -3]) -> ArrayPointT: ...
        @overload
        def sum(self, axis: Literal[1, -2]) -> ArrayPointT: ...
        @overload
        def sum(self, axis: Literal[2, -1]) -> np.ndarray[tuple[H, W], np.dtype[DTypeT]]: ...
        @overload
        def sum(self, axis: None = None) -> DTypeT: ...  # pyright: ignore[reportOverlappingOverload]
        @overload
        def sum(
            self,
            axis: Any = None,
            dtype: Any = None,
            out: Any = None,
            keepdims: bool = False,
            initial: Any = ...,
            *,
            where: Any = ...,
        ) -> np.ndarray[Any, np.dtype[DTypeT]]: ...
        def sum(  # type: ignore[override]
            self,
            axis: Any = None,
            dtype: Any = None,
            out: Any = None,
            keepdims: bool = False,
            initial: Any = ...,
            *,
            where: Any = ...,
        ) -> Any: ...

    else:

        def _reduce_map(
            self,
            method_name: str,
            axis: Any = None,
            *,
            out: Any = None,
            keepdims: bool = False,
            float_result: bool = False,
            **kwargs: Any,
        ) -> Any:
            kwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
            res = getattr(self.view(np.ndarray), method_name)(axis=axis, out=out, keepdims=keepdims, **kwargs)
            if out is None and not keepdims and axis is not None and isinstance(res, np.ndarray):
                axes = {a % 3 for a in (axis if isinstance(axis, Iterable) else (axis,))}
                if axes == {0, 1} and res.shape == (2,):
                    pt_cls = Point if float_result else self._POINT_CLS
                    return pt_cls._wrap_as_point(res)
                if axes in ({0}, {1}) and res.ndim == 2 and res.shape[-1] == 2:
                    arr_cls = PointArray if float_result else self._ARRAY_CLS
                    return res.astype(arr_cls._DTYPE, copy=False).view(arr_cls)
            return res

        # fmt: off
        def mean(self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = np._NoValue) -> Any:
            return self._reduce_map("mean", axis=axis, dtype=dtype, out=out, keepdims=keepdims, float_result=True, where=where)

        def std(self, axis: Any = None, dtype: Any = None, out: Any = None, ddof: int = 0, keepdims: bool = False, *, where: Any = np._NoValue) -> Any:
            return self._reduce_map("std", axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, float_result=True, where=where)

        def var(self, axis: Any = None, dtype: Any = None, out: Any = None, ddof: int = 0, keepdims: bool = False, *, where: Any = np._NoValue) -> Any:
            return self._reduce_map("var", axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, float_result=True, where=where)

        def sum(self, axis: Any = None, dtype: Any = None, out: Any = None, keepdims: bool = False, initial: Any = np._NoValue, *, where: Any = np._NoValue) -> Any:
            return self._reduce_map("sum", axis=axis, dtype=dtype, out=out, keepdims=keepdims, initial=initial, where=where)
        # fmt: on

    def __bool__(self) -> bool:
        return self.size > 0

    @property
    def T(self) -> np.ndarray[tuple[Literal[2], W, H], np.dtype[DTypeT]]:  # type: ignore[override]
        return self.view(np.ndarray).T

    def transpose(self, *axes: Any) -> np.ndarray[Any, np.dtype[DTypeT]]:  # type: ignore[override]
        return self.view(np.ndarray).transpose(*axes)

    @property
    def y(self) -> np.ndarray[tuple[H, W], np.dtype[DTypeT]]:
        return self.view(np.ndarray)[..., 0]

    @property
    def x(self) -> np.ndarray[tuple[H, W], np.dtype[DTypeT]]:
        return self.view(np.ndarray)[..., 1]

    @property
    def ndarray(self) -> np.ndarray[tuple[H, W, Literal[2]], np.dtype[DTypeT]]:
        return self.view(np.ndarray)

    @property
    def norm(self) -> np.ndarray[tuple[H, W], np.dtype[np.float64]]:
        arr = self.view(np.ndarray)
        return np.hypot(arr[..., 0], arr[..., 1])

    @property
    def sqr_norm(self) -> np.ndarray[tuple[H, W], np.dtype[DTypeT]]:
        arr = self.view(np.ndarray)
        return arr[..., 0] ** 2 + arr[..., 1] ** 2

    def angle(self) -> np.ndarray[tuple[H, W], np.dtype[np.float64]]:
        arr = self.view(np.ndarray)
        return np.arctan2(arr[..., 0], arr[..., 1])

    def normalized(self) -> PointMap[H, W]:
        src = self.view(np.ndarray)
        n = np.hypot(src[..., 0], src[..., 1])
        nonzero = n > 0
        out = src.astype(np.float64, copy=True)
        out[nonzero] /= n[nonzero, np.newaxis]
        return out.view(PointMap)

    @overload
    def round(self, decimals: Literal[0] = 0, out: None = None) -> IntPointMap[H, W]: ...
    @overload
    def round(self, decimals: int, out: None = None) -> Self: ...
    @overload
    def round[T: npt.NDArray[Any]](self, decimals: int = 0, *, out: T) -> T: ...
    @overload
    def round[T: npt.NDArray[Any]](self, decimals: int, out: T) -> T: ...
    def round(self, decimals: int = 0, out: Any = None) -> Any:  # type: ignore[override]
        if out is not None:
            out_arr = out.view(np.ndarray) if isinstance(out, np.ndarray) else out
            np.round(self.view(np.ndarray), decimals=decimals, out=out_arr)
            return out
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.copy().view(IntPointMap)
        with _forward_warnings():
            r = np.round(self.view(np.ndarray), decimals=decimals)
            if decimals <= 0:
                return r.astype(np.int64).view(IntPointMap)
            return r.astype(self._DTYPE).view(type(self))

    def ceil(self) -> IntPointMap[H, W]:
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.copy().view(IntPointMap)
        with _forward_warnings():
            return np.ceil(self.view(np.ndarray)).astype(np.int64).view(IntPointMap)

    def floor(self) -> IntPointMap[H, W]:
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.copy().view(IntPointMap)
        with _forward_warnings():
            return np.floor(self.view(np.ndarray)).astype(np.int64).view(IntPointMap)

    def as_array(self) -> ArrayPointT:
        return self.view(np.ndarray).reshape(-1, 2).view(self._ARRAY_CLS)  # type: ignore

    def as_int(self) -> IntPointMap[H, W]:
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self.view(IntPointMap)
        with _forward_warnings():
            return np.rint(self.view(np.ndarray)).astype(np.int64).view(IntPointMap)

    def as_float(self) -> PointMap[H, W]:
        return self.view(np.ndarray).astype(np.float64, copy=False).view(PointMap)

    def as_vector(self) -> VectorMap[H, W]:
        return self.view(np.ndarray).astype(np.float32, copy=False).view(VectorMap)

    ##############################
    ##   Pydantic integration ##
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        from pydantic_core import core_schema

        def validate(value: Any) -> Self:
            if isinstance(value, cls):
                return value
            try:
                return cls.as_map(value, copy=True)
            except TypeError as e:
                raise ValueError(str(e)) from e

        item_schema = core_schema.float_schema() if np.issubdtype(cls._DTYPE, np.floating) else core_schema.int_schema()
        point_schema = core_schema.list_schema(item_schema, min_length=2, max_length=2)
        map_schema = core_schema.list_schema(core_schema.list_schema(point_schema))
        py_schema = core_schema.no_info_plain_validator_function(validate)

        return core_schema.json_or_python_schema(
            json_schema=core_schema.no_info_after_validator_function(validate, map_schema),
            python_schema=py_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda m: m.view(np.ndarray).tolist(),
                return_schema=map_schema,
            ),
        )


class PointMap[H: int, W: int](
    _MutableInPlaceOpsMixin["PointMapLike | PointArrayLike | float", "PointMapLike | PointArrayLike | float"],
    _GeomOpsMixin[
        "PointMap[H, W]",
        "PointMap[H, W]",
        Never,
        Never,
        "PointMap[Any, Any]",
        "PointMap[Any, Any]",
        "PointMapLike | PointArrayLike | float",
        "PointMapLike | PointArrayLike | float",
    ],
    _PointMapMixin[
        Point,
        PointArray[Any],
        "PointMap[Any, Any]",
        "PointLike",
        "PointArrayLike",
        "PointMapLike",
        float,
        np.ndarray[tuple[H, W], np.dtype[np.float64]],
    ],
    _BasePointMap[H, W, np.float64, Point, PointArray[Any]],
):
    """Mutable 2D floating-point vector field of shape (H, W, 2)."""

    _DTYPE = np.dtype(np.float64)
    _POINT_CLS = Point
    _ARRAY_CLS = PointArray

    def as_float(self) -> PointMap[H, W]:
        return self


class IntPointMap[H: int, W: int](
    _MutableInPlaceOpsMixin["IntPointMapLikeStrict | IntPointArrayLikeStrict | IntPointLikeStrict | int", Never],
    _GeomOpsMixin[
        "IntPointMap[H, W]",
        "PointMap[H, W]",
        Never,
        Never,
        "IntPointMap[Any, Any]",
        "PointMap[Any, Any]",
        "IntPointMapLikeStrict | IntPointArrayLikeStrict | IntPointLikeStrict | int",
        "PointMapLike | PointArrayLike | float",
    ],
    _PointMapMixin[
        IntPoint,
        IntPointArray[Any],
        "IntPointMap[Any, Any]",
        "IntPointLike",
        "IntPointArrayLike",
        "IntPointMapLike",
        int,
        np.ndarray[tuple[H, W], np.dtype[np.int64]],
    ],
    _BasePointMap[H, W, np.int64, IntPoint, IntPointArray[Any]],
):
    """Mutable 2D integer vector field of shape (H, W, 2)."""

    _DTYPE = np.dtype(np.int64)
    _POINT_CLS = IntPoint
    _ARRAY_CLS = IntPointArray

    @classmethod
    def as_map(cls, s: Any, copy: bool = False) -> Self:
        if np.issubdtype(minimal_dtype(s), np.floating):
            raise TypeError("Non-integer float array cannot be cast losslessly to IntPointMap")
        return super().as_map(s, copy=copy)

    def as_int(self) -> IntPointMap[H, W]:
        return self

    if not TYPE_CHECKING:

        def __setitem__(self, key, value):
            if np.issubdtype(minimal_dtype(value), np.floating):
                raise TypeError("Cannot assign floating-point values to IntPointMap")
            super().__setitem__(key, value)


if TYPE_CHECKING:
    _Float32LiteralLike = (
        FloatPairTuple
        | IntPairTuple
        | list[FloatPairTuple]
        | list[IntPairTuple]
        | Sequence[Sequence[FloatPairTuple]]
        | Sequence[Sequence[IntPairTuple]]
        | FloatPairArray
        | IntPairArray
        | float
        | int
    )


class VectorMap[H: int, W: int](
    _MutableInPlaceOpsMixin[
        "VectorMap[Any, Any] | npt.NDArray[np.float32] | _Float32LiteralLike",
        "VectorMap[Any, Any] | npt.NDArray[np.float32] | _Float32LiteralLike",
    ],
    _GeomOpsMixin[
        "VectorMap[H, W]",
        "PointMap[H, W]",
        Never,
        Never,
        "VectorMap[Any, Any]",
        "PointMap[Any, Any]",
        "VectorMap[Any, Any] | npt.NDArray[np.float32] | _Float32LiteralLike",
        "PointMapLike | PointArrayLike | PointLike",
    ],
    _PointMapMixin[
        Point,
        PointArray[Any],
        "VectorMap[Any, Any]",
        "PointLike",
        "PointArrayLike",
        "VectorMapLike",
        float,
        np.ndarray[tuple[H, W], np.dtype[np.float32]],
    ],
    _BasePointMap[H, W, np.float32, Point, PointArray[Any]],
):
    """Mutable 2D single-precision (float32) vector field of shape (H, W, 2)."""

    _DTYPE = np.dtype(np.float32)
    _POINT_CLS = Point
    _ARRAY_CLS = PointArray

    @property
    def norm(self) -> np.ndarray[tuple[H, W], np.dtype[np.float32]]:  # type: ignore[override]
        arr = self.view(np.ndarray)
        return np.hypot(arr[..., 0], arr[..., 1])

    def angle(self) -> np.ndarray[tuple[H, W], np.dtype[np.float32]]:  # type: ignore[override]
        arr = self.view(np.ndarray)
        return np.arctan2(arr[..., 0], arr[..., 1])

    def normalized(self) -> VectorMap[H, W]:  # type: ignore[override]
        src = self.view(np.ndarray)
        n = np.hypot(src[..., 0], src[..., 1])
        nonzero = n > 0
        out = src.copy()
        out[nonzero] /= n[nonzero, np.newaxis]
        return out.view(VectorMap)

    def as_vector(self) -> VectorMap[H, W]:
        return self

    def dot_prod(self, other: VectorMapLike) -> np.ndarray[tuple[H, W], np.dtype[np.float32]]:
        """Element-wise dot product with another vector field or vector."""
        other_arr = VectorMap.as_map(other, copy=False).view(np.ndarray)
        arr = self.view(np.ndarray)
        return arr[..., 0] * other_arr[..., 0] + arr[..., 1] * other_arr[..., 1]

    def cross(self, other: VectorMapLike) -> np.ndarray[tuple[H, W], np.dtype[np.float32]]:
        """Element-wise 2D cross product (determinant: x1*y2 - y1*x2)."""
        other_arr = VectorMap.as_map(other, copy=False).view(np.ndarray)
        arr = self.view(np.ndarray)
        return arr[..., 1] * other_arr[..., 0] - arr[..., 0] * other_arr[..., 1]


as_vector_map = VectorMap.as_map


as_point_map = PointMap.as_map
as_int_point_map = IntPointMap.as_map
as_vector_map = VectorMap.as_map

##########################################################
#    === RECTANGLES: Rect, IntRect ===
##########################################################


class _BaseRect[
    DTypeT: np.floating[Any] | np.integer[Any],
    ItemT: float | int,
    PointT: _BasePoint[Any, Any],
    PointArrayT: _BasePointArray[Any, Any, Any],
](_BasePointArray[Literal[2], DTypeT, _BasePoint[DTypeT, ItemT]]):
    """Base immutable 2D rectangle class parameterized by NumPy dtype, Point, and PointArray subclasses."""

    _ARRAY_CLS: ClassVar[type[_BasePointArray[Any, Any, Any]]]

    @overload
    def __new__(cls, rect: RectLike) -> Self: ...
    @overload
    def __new__(cls, p0: PointLike, p1: PointLike) -> Self: ...
    def __new__(cls, rect_or_p0: RectLike | PointLike, p1: PointLike | None = None) -> Self:  # type: ignore
        if p1 is not None:
            tl_pt = cls._POINT_CLS.as_point(rect_or_p0, copy=False)  # type: ignore
            br_pt = cls._POINT_CLS.as_point(p1, copy=False)
            return cls._from_points(tl_pt, br_pt)
        return cls.as_rect(rect_or_p0, copy=True)

    @classmethod
    def by_dtype(cls, dtype: npt.DTypeLike) -> type[_BaseRect[Any, Any, Any, Any]]:
        return IntRect if np.issubdtype(np.dtype(dtype), np.integer) else Rect

    @classmethod
    @functools.cache
    def EMPTY(cls) -> Self:
        raise NotImplementedError

    @classmethod
    def _wrap_as_rect(cls, arr: np.ndarray[Any, Any]) -> Self:
        with _forward_warnings():
            rc = arr.astype(cls._DTYPE, copy=False)
        rc.flags.writeable = False
        return rc.view(cls)

    @classmethod
    def as_rect(cls, s: RectLike | PointLike, *, copy: bool = False, positive_size: bool = False) -> Self:
        if isinstance(s, cls):
            return (s.ndarray.copy() if copy else s).view(cls)

        # Try parsing as a single PointLike -> Rect((0, 0), s)
        try:
            pt = cls._POINT_CLS.as_point(s, copy=False)  # type: ignore
            origin = cls._POINT_CLS.as_point((0, 0), copy=False)
            return cls._from_points(origin, pt, positive_size=positive_size)
        except (ValueError, TypeError):
            pass

        if isinstance(s, np.ndarray):
            if s.shape == (2, 2):
                return cls._from_points(cls._POINT_CLS.as_point(s[0]), cls._POINT_CLS.as_point(s[1]))  # type: ignore
            if s.shape == (4,):
                return cls._from_points(cls._POINT_CLS.as_point(s[:2]), cls._POINT_CLS.as_point(s[2:]))
            raise ValueError(f"Expected ndarray of shape (2, 2) or (4,), got {s.shape}")

        if isinstance(s, Sequence) and not isinstance(s, str):
            if len(s) == 2:
                return cls._from_points(cls._POINT_CLS.as_point(s[0]), cls._POINT_CLS.as_point(s[1]))  # type: ignore
            if len(s) == 4 and all(np.isscalar(_) for _ in s):
                as_item = cls._POINT_CLS._as_item
                return cls._from_points(
                    cls._POINT_CLS(as_item(s[0]), as_item(s[1])),
                    cls._POINT_CLS(as_item(s[2]), as_item(s[3])),
                )

        raise TypeError(f"Invalid rect input: {s}")

    def __bool__(self) -> bool:
        return not self.is_empty()

    def is_empty(self) -> bool:
        raise NotImplementedError

    @classmethod
    def _from_points(
        cls, p0: _BasePoint[DTypeT, ItemT], p1: _BasePoint[DTypeT, ItemT], *, positive_size: bool = False
    ) -> Self:
        as_item = cls._POINT_CLS._as_item
        p0_ = p0.view(np.ndarray)
        p1_ = p1.view(np.ndarray)
        y0, x0 = as_item(p0_[0]), as_item(p0_[1])
        y1, x1 = as_item(p1_[0]), as_item(p1_[1])
        if positive_size:
            if y0 > y1:
                y0, y1 = y1, y0
            if x0 > x1:
                x0, x1 = x1, x0
        return cls._wrap_as_rect(np.array([[y0, x0], [y1, x1]], dtype=cls._DTYPE))

    @staticmethod
    def _flatten_rects(*rects: Iterable[RectLike] | RectLike) -> list[_BaseRect]:
        flat: tuple[RectLike, ...] = sum(
            ((r,) if isinstance(r, (_BaseRect, str, np.ndarray)) else tuple(r) for r in rects), ()
        )  # type: ignore
        result: list[_BaseRect] = []
        for r in flat:
            if isinstance(r, _BaseRect):
                result.append(r)
            else:
                rc_cls = _BaseRect.by_dtype(minimal_dtype(r))
                result.append(rc_cls.as_rect(r, copy=False))
        return result

    @classmethod
    def _wrap_ufunc_result(cls, res: Any) -> Any:
        wrapped = super()._wrap_ufunc_result(res)
        if isinstance(wrapped, _BasePointArray) and len(wrapped) == 2:
            return cls.by_dtype(wrapped._DTYPE)._wrap_as_rect(wrapped.view(np.ndarray))
        return wrapped

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if "out" in kwargs:
            raise TypeError("Rect objects are immutable and do not support in-place operations")

        args = []
        for x in inputs:
            if isinstance(x, np.ndarray):
                args.append(x.view(np.ndarray))
            elif np.isscalar(x) and not isinstance(x, str):
                args.append(x)
            else:
                dt = minimal_dtype(x)
                pt_cls = _BasePoint.by_dtype(dt)
                rc_cls = _BaseRect.by_dtype(dt)
                try:
                    args.append(pt_cls.as_point(x, copy=False).view(np.ndarray))
                except (ValueError, TypeError):
                    try:
                        args.append(rc_cls.as_rect(x, copy=False).view(np.ndarray))
                    except (ValueError, TypeError):
                        args.append(x)

        with _forward_warnings() if ufunc in _RISKY_UFUNCS else _NO_WARN_CTX:
            result = getattr(ufunc, method)(*args, **kwargs)

        if result is NotImplemented:
            return NotImplemented
        if isinstance(result, tuple):
            return tuple(self._wrap_ufunc_result(x) for x in result)
        return self._wrap_ufunc_result(result)

    def __array_finalize__(self, obj):
        if obj is not None and np.shares_memory(self, obj):
            self.flags.writeable = False

    def copy(self, order: Literal["C", "F", "A", "K"] | None = None) -> np.ndarray[Any, np.dtype[DTypeT]]:
        return self.view(np.ndarray).copy(order=order)

    def __setitem__(self, key, value):
        raise TypeError("Rect objects are immutable and do not support item assignment")

    if not TYPE_CHECKING:

        def __getitem__(self, key):
            result = np.ndarray.__getitem__(self, key)
            if isinstance(result, np.ndarray) and result.shape == (2,) and not isinstance(key, tuple):
                return self._POINT_CLS._wrap_as_point(result.copy())
            if isinstance(result, _BaseRect) and result.shape != (2, 2):
                return result.view(np.ndarray)
            return result

        def __and__(self, other):
            return _BaseRect.intersection(self, other)

        def __or__(self, other):
            return _BaseRect.union(self, other)

        def __rand__(self, other):
            return _BaseRect.intersection(self, other)

        def __ror__(self, other):
            return _BaseRect.union(self, other)

    def __eq__(self, other: object) -> bool:
        if np.isscalar(other) and not isinstance(other, str):
            return False
        try:
            other_rect = other if isinstance(other, _BaseRect) else Rect.as_rect(other, copy=False)  # type: ignore
            return bool(np.allclose(self.view(np.ndarray), other_rect.view(np.ndarray)))
        except (ValueError, TypeError):
            return False

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:  # type: ignore
        r = self.view(np.ndarray)
        return hash((float(r[0, 0]), float(r[0, 1]), float(r[1, 0]), float(r[1, 1])))

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.top_left} -> {self.bottom_right})"

    @classmethod
    def bounding_box(cls, *points: PointArrayLike) -> Self:
        min_y, min_x = np.inf, np.inf
        max_y, max_x = -np.inf, -np.inf
        for pts in points:
            pts = cls._ARRAY_CLS.as_array(pts, copy=False).drop_nan().view(np.ndarray)
            if len(pts) == 0:
                return cls.EMPTY()
            min_y_, min_x_ = pts.min(axis=0)
            max_y_, max_x_ = pts.max(axis=0)
            min_y, min_x = min(min_y, min_y_), min(min_x, min_x_)
            max_y, max_x = max(max_y, max_y_), max(max_x, max_x_)
        as_item = cls._POINT_CLS._as_item
        return cls._from_points(
            cls._POINT_CLS(as_item(min_y), as_item(min_x)),
            cls._POINT_CLS(as_item(max_y), as_item(max_x)),
        )

    @classmethod
    def union(cls, *rects: Iterable[RectLike] | RectLike) -> _BaseRect:
        rects_ = [r for r in cls._flatten_rects(*rects) if not r.is_empty()]
        if len(rects_) == 0:
            return cls.EMPTY()
        if len(rects_) == 1:
            return rects_[0]
        # Promote to Rect if any input is float-based or if called explicitly on Rect
        target_cls = Rect if (cls is Rect or any(isinstance(r, Rect) for r in rects_)) else IntRect
        return target_cls.bounding_box(np.concatenate([r.view(np.ndarray) for r in rects_], axis=0))

    @classmethod
    def intersection(cls, *rects: Iterable[RectLike] | RectLike) -> _BaseRect:
        rects_ = cls._flatten_rects(*rects)
        if len(rects_) == 0 or any(r.is_empty() for r in rects_):
            return cls.EMPTY()
        if len(rects_) == 1:
            return rects_[0]
        target_cls = Rect if (cls is Rect or any(isinstance(r, Rect) for r in rects_)) else IntRect
        points = np.stack([r.view(np.ndarray) for r in rects_], axis=0)
        inter_top_left = np.max(points[:, 0, :], axis=0)
        inter_bottom_right = np.min(points[:, 1, :], axis=0)
        if np.any(inter_top_left > inter_bottom_right):
            return target_cls.EMPTY()
        return target_cls._from_points(
            target_cls._POINT_CLS.as_point(inter_top_left),
            target_cls._POINT_CLS.as_point(inter_bottom_right),
        )

    @property
    def p0(self) -> PointT:
        return self._POINT_CLS._wrap_as_point(self.view(np.ndarray)[0].copy())  # type: ignore

    @property
    def p1(self) -> PointT:
        return self._POINT_CLS._wrap_as_point(self.view(np.ndarray)[1].copy())  # type: ignore

    @property
    def top_left(self) -> PointT:
        r = self.view(np.ndarray)
        return self._POINT_CLS(min(r[0, 0], r[1, 0]), min(r[0, 1], r[1, 1]))  # type: ignore

    @property
    def bottom_right(self) -> PointT:
        r = self.view(np.ndarray)
        return self._POINT_CLS(max(r[0, 0], r[1, 0]), max(r[0, 1], r[1, 1]))  # type: ignore

    @property
    def top_right(self) -> PointT:
        r = self.view(np.ndarray)
        return self._POINT_CLS(min(r[0, 0], r[1, 0]), max(r[0, 1], r[1, 1]))  # type: ignore

    @property
    def bottom_left(self) -> PointT:
        r = self.view(np.ndarray)
        return self._POINT_CLS(max(r[0, 0], r[1, 0]), min(r[0, 1], r[1, 1]))  # type: ignore

    @property
    def sizes(self) -> PointT:
        r = self.view(np.ndarray)
        return self._POINT_CLS(abs(r[1, 0] - r[0, 0]), abs(r[1, 1] - r[0, 1]))  # type: ignore

    @property
    def signed_sizes(self) -> PointT:
        r = self.view(np.ndarray)
        return self._POINT_CLS(r[1, 0] - r[0, 0], r[1, 1] - r[0, 1])  # type: ignore

    @property
    def top(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(min(r[0, 0], r[1, 0]))

    @property
    def left(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(min(r[0, 1], r[1, 1]))

    @property
    def bottom(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(max(r[0, 0], r[1, 0]))

    @property
    def right(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(max(r[0, 1], r[1, 1]))

    @property
    def h(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(abs(r[1, 0] - r[0, 0]))

    @property
    def signed_h(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(r[1, 0] - r[0, 0])

    @property
    def w(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(abs(r[1, 1] - r[0, 1]))

    @property
    def signed_w(self) -> ItemT:
        r = self.view(np.ndarray)
        return self._POINT_CLS._as_item(r[1, 1] - r[0, 1])

    @property
    def center(self) -> Point:
        r = self.view(np.ndarray)
        return Point((float(r[0, 0]) + float(r[1, 0])) / 2.0, (float(r[0, 1]) + float(r[1, 1])) / 2.0)

    @property
    def area(self) -> ItemT:
        r = self.view(np.ndarray)
        return abs(self._POINT_CLS._as_item((r[1, 0] - r[0, 0]) * (r[1, 1] - r[0, 1])))

    @property
    def tuple(self) -> tuple[tuple[ItemT, ItemT], tuple[ItemT, ItemT]]:
        r = self.view(np.ndarray)
        as_item = self._POINT_CLS._as_item
        return (as_item(r[0, 0]), as_item(r[0, 1])), (as_item(r[1, 0]), as_item(r[1, 1]))

    @property
    def ndarray(self) -> np.ndarray[tuple[Literal[2], Literal[2]], np.dtype[DTypeT]]:
        return self.view(np.ndarray)

    def corners(self) -> PointArrayT:
        r = self.view(np.ndarray)
        p0_top = r[0, 1] < r[1, 1]
        p0_left = r[0, 0] < r[1, 0]
        return self._ARRAY_CLS(
            [
                (r[0, 0] if p0_left else r[1, 0], r[0, 1] if p0_top else r[1, 1]),  # top-left
                (r[0, 0] if p0_left else r[1, 0], r[1, 1] if p0_top else r[0, 1]),  # bottom-left
                (r[1, 0] if p0_left else r[0, 0], r[1, 1] if p0_top else r[0, 1]),  # bottom-right
                (r[1, 0] if p0_left else r[0, 0], r[0, 1] if p0_top else r[1, 1]),  # top-right
            ],
            copy=False,
        )  # type: ignore

    def contains(self, other: PointLike | RectLike) -> bool:
        try:
            pt = other if isinstance(other, _BasePoint) else Point.as_point(other, copy=False)  # type: ignore
            p_arr = pt.view(np.ndarray)
            return (self.top <= p_arr[0] <= self.bottom) and (self.left <= p_arr[1] <= self.right)
        except (ValueError, TypeError):
            other_rect = other if isinstance(other, _BaseRect) else Rect.as_rect(other, copy=False)  # type: ignore
            return (
                self.top <= other_rect.top
                and self.left <= other_rect.left
                and self.bottom >= other_rect.bottom
                and self.right >= other_rect.right
            )

    @overload
    def contains_point(self, pts: PointArrayLikeStrict) -> Bool1DArray: ...  # pyright: ignore[reportOverlappingOverload]
    @overload
    def contains_point(self, pts: PointMapLikeStrict) -> Bool2DArray: ...
    @overload
    def contains_point(self, pts: PointLike) -> bool: ...
    def contains_point(self, pts: PointMapLike) -> bool | Bool1DArray | Bool2DArray:
        try:
            pts_arr = Point.as_point(pts, copy=False).view(np.ndarray)  # type: ignore
            single_pts = True
        except (ValueError, TypeError):
            single_pts = False
            try:
                pts_arr = PointArray.as_array(pts, copy=False).view(np.ndarray)
            except (ValueError, TypeError):
                pts_arr = PointMap.as_map(pts, copy=False).view(np.ndarray)
        out = (
            (self.top <= pts_arr[..., 0])
            & (pts_arr[..., 0] <= self.bottom)
            & (self.left <= pts_arr[..., 1])
            & (pts_arr[..., 1] <= self.right)
        )
        return bool(out) if single_pts else out

    def contains_rect(self, other: RectLike) -> bool:
        other_rect = other if isinstance(other, _BaseRect) else Rect.as_rect(other, copy=False)  # type: ignore
        return (
            self.top <= other_rect.top
            and self.left <= other_rect.left
            and self.bottom >= other_rect.bottom
            and self.right >= other_rect.right
        )

    def crop(self, points: PointArrayLike) -> PointArray[Any]:
        pts = PointArray.as_array(points, copy=False)
        rect = self.view(np.ndarray)
        clipped_y = np.clip(pts.y, rect[0, 0], rect[1, 0])
        clipped_x = np.clip(pts.x, rect[0, 1], rect[1, 1])
        return np.stack((clipped_y, clipped_x), axis=-1).view(PointArray)

    @overload
    def round(self, decimals: Literal[0] = 0, out: None = None) -> IntRect: ...
    @overload
    def round(self, decimals: int, out: None = None) -> Self: ...
    def round(self, decimals: int = 0, out: Any = None) -> Any:  # type: ignore[override]
        if out is not None:
            raise TypeError("Rect objects are immutable and do not support 'out'")
        if self.is_empty():
            return IntRect.EMPTY() if decimals <= 0 else self
        if np.issubdtype(self._DTYPE.type, np.integer):
            return self
        r = np.round(self.view(np.ndarray), decimals=decimals)
        return IntRect._wrap_as_rect(r) if decimals <= 0 else self._wrap_as_rect(r)

    def ceil(self) -> IntRect:  # type: ignore[override]
        if self.is_empty():
            return IntRect.EMPTY()
        return self if isinstance(self, IntRect) else IntRect._wrap_as_rect(np.ceil(self.view(np.ndarray)))

    def floor(self) -> IntRect:  # type: ignore[override]
        if self.is_empty():
            return IntRect.EMPTY()
        return self if isinstance(self, IntRect) else IntRect._wrap_as_rect(np.floor(self.view(np.ndarray)))

    def as_int(self) -> _BaseRect[np.int64, int, IntPoint, IntPointArray[Literal[2]]]:  # type: ignore
        if self.is_empty():
            return IntRect.EMPTY()
        return IntRect(self.p0.as_int(), self.p1.as_int())

    def as_outer_int(self) -> IntRect:
        if self.is_empty():
            return IntRect.EMPTY()
        r = self.view(np.ndarray)
        h_neg = r[1, 0] < r[0, 0]
        w_neg = r[1, 1] < r[0, 1]
        top_left = self.top_left.floor()
        bottom_right = self.bottom_right.ceil()
        return IntRect(
            self._POINT_CLS(top_left.y if not h_neg else bottom_right.y, top_left.x if not w_neg else bottom_right.x),
            self._POINT_CLS(bottom_right.y if not h_neg else top_left.y, bottom_right.x if not w_neg else top_left.x),
        )

    def as_inner_int(self) -> IntRect:
        if self.is_empty():
            return IntRect.EMPTY()
        r = self.view(np.ndarray)
        h_neg = r[1, 0] < r[0, 0]
        w_neg = r[1, 1] < r[0, 1]
        top_left = self.top_left.ceil()
        bottom_right = self.bottom_right.floor()
        return IntRect(
            self._POINT_CLS(top_left.y if not h_neg else bottom_right.y, top_left.x if not w_neg else bottom_right.x),
            self._POINT_CLS(bottom_right.y if not h_neg else top_left.y, bottom_right.x if not w_neg else top_left.x),
        )

    def as_positive_size(self) -> Self:
        if self.is_empty():
            return self
        return self._from_points(self.top_left, self.bottom_right)

    def as_float(self) -> _BaseRect[np.float64, float, Point, PointArray[Literal[2]]]:  # type: ignore
        if self.is_empty():
            return Rect.EMPTY()
        return Rect(self.top_left.as_float(), self.bottom_right.as_float())

    @overload
    def pad(self, pad: ItemT | tuple[ItemT, ItemT], /) -> Self: ...
    @overload
    def pad(self, vertical: ItemT, horizontal: ItemT, /) -> Self: ...
    @overload
    def pad(self, y0: ItemT, x0: ItemT, y1: ItemT, x1: ItemT, /) -> Self: ...
    def pad(self, *pad: ItemT | Iterable[ItemT]) -> Self:
        padding = sum(((p,) if np.isscalar(p) else tuple(p) for p in pad), ())  # type: ignore
        as_item = self._POINT_CLS._as_item
        if len(padding) == 1:
            y0 = x0 = y1 = x1 = as_item(padding[0])
        elif len(padding) == 2:
            y0 = y1 = as_item(padding[0])
            x0 = x1 = as_item(padding[1])
        elif len(padding) == 4:
            y0, x0, y1, x1 = map(as_item, padding)
        else:
            raise ValueError("pad() expects 1, 2, or 4 values for padding")
        rect = self.view(np.ndarray)
        return self._from_points(
            self._POINT_CLS(rect[0, 0] - y0, rect[0, 1] - x0),  # type: ignore[arg-type]
            self._POINT_CLS(rect[1, 0] + y1, rect[1, 1] + x1),  # type: ignore[arg-type]
        )

    ###############################
    ##   Pydantic integration ##
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        from pydantic_core import core_schema

        def validate(value: Any) -> Self:
            if isinstance(value, cls):
                return value
            try:
                return cls.as_rect(value, copy=True)
            except TypeError as e:
                raise ValueError(str(e)) from e

        item_schema = core_schema.float_schema() if np.issubdtype(cls._DTYPE, np.floating) else core_schema.int_schema()
        point_schema = core_schema.tuple_schema([item_schema, item_schema])
        rect_schema = core_schema.tuple_schema([point_schema, point_schema])
        py_schema = core_schema.no_info_plain_validator_function(validate)

        return core_schema.json_or_python_schema(
            json_schema=core_schema.no_info_after_validator_function(
                validate,
                core_schema.union_schema(
                    [
                        rect_schema,
                        core_schema.tuple_schema([item_schema, item_schema, item_schema, item_schema]),
                        point_schema,
                    ]
                ),
            ),
            python_schema=py_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda rect: rect.tuple,
                return_schema=rect_schema,
            ),
        )


if TYPE_CHECKING:
    type _RectInputs = (
        Rect | IntRect | tuple[PointLike, PointLike] | tuple[float, float, float, float] | npt.NDArray[Any]
    )
    type _IntRectInputs = (
        IntRect
        | tuple[IntPointLikeStrict, IntPointLikeStrict]
        | tuple[int, int, int, int]
        | npt.NDArray[np.integer[Any]]
    )


class Rect(
    _ImmutableOpsMixin,
    _GeomOpsMixin[
        "Rect",
        "Rect",
        "Rect",
        "Rect",
        Never,
        Never,
        "PointArrayLike | _RectInputs | float",
        "PointArrayLike | _RectInputs | float",
    ],
    _RectSetOpsMixin["_RectInputs", "_RectInputs", "Rect"],
    _RectIndexMixin[Point, float],
    _BaseRect[np.float64, float, Point, PointArray[Literal[2]]],
):
    """Immutable 2D floating-point rectangle defined by top-left and bottom-right corners."""

    _DTYPE = np.dtype(np.float64)
    _POINT_CLS = Point
    _ARRAY_CLS = PointArray

    if TYPE_CHECKING:

        @overload
        def __new__(cls, rect_or_p0: RectLike | PointLike) -> Self: ...
        @overload
        def __new__(cls, rect_or_p0: PointLike, p1: PointLike) -> Self: ...
        def __new__(cls, rect_or_p0: Any, p1: Any = None) -> Self: ...

    @classmethod
    def from_center(cls, center: PointLike, shape: float | PointLike) -> Self:
        c = Point.as_point(center, copy=False)
        halfS = (Point(shape, shape) if np.isscalar(shape) else Point.as_point(shape, copy=False)) / 2  # pyright: ignore[reportArgumentType]
        return cls._from_points(c - halfS, c + halfS)

    @classmethod
    @functools.cache
    def EMPTY(cls) -> Self:
        return cls._from_points(Point(float("inf"), float("inf")), Point(float("-inf"), float("-inf")))

    def is_empty(self) -> bool:
        if self is Rect.EMPTY():
            return True
        rect = self.view(np.ndarray)
        return not np.isfinite(rect).all() and bool(np.isposinf(rect[1]).all() and np.isneginf(rect[0]).all())


class IntRect(
    _ImmutableOpsMixin,
    _GeomOpsMixin[
        "IntRect",
        "Rect",
        "IntRect",
        "Rect",
        Never,
        Never,
        "IntPointLike | int | _IntRectInputs",
        "PointArrayLike | _RectInputs | float",
    ],
    _RectSetOpsMixin["_IntRectInputs", "_RectInputs", "Rect"],
    _RectIndexMixin[IntPoint, int],
    _BaseRect[np.int64, int, IntPoint, IntPointArray[Literal[2]]],
):
    """Immutable 2D integer rectangle defined by top-left and bottom-right corners."""

    _DTYPE = np.dtype(np.int64)
    _POINT_CLS = IntPoint
    _ARRAY_CLS = IntPointArray
    if TYPE_CHECKING:

        @overload
        def __new__(cls, rect_or_p0: IntRectLike | IntPointLike) -> Self: ...
        @overload
        def __new__(cls, rect_or_p0: IntPointLike, p1: IntPointLike) -> Self: ...
        def __new__(cls, rect_or_p0: Any, p1: Any = None) -> Self: ...

    @classmethod
    def as_rect(cls, s: RectLike | PointLike, *, copy: bool = False, positive_size: bool = False) -> Self:
        # Reject non-integer floats during implicit ufunc casting so IntRect + (0.5, 1.5) promotes to Rect
        if np.issubdtype(minimal_dtype(s), np.floating):
            raise TypeError("Non-integer values cannot be cast losslessly to IntRect")
        return super().as_rect(s, copy=copy, positive_size=positive_size)

    @classmethod
    def bounding_box(cls, *points: PointArrayLike) -> IntRect:
        return Rect.bounding_box(*points).as_outer_int()

    @classmethod
    def from_center(cls, center: IntPointLikeStrict, shape: IntPointLikeStrict) -> Self:
        c = IntPoint.as_point(center, copy=False)
        s = IntPoint.as_point(shape, copy=False)
        p0 = c - s // 2
        return cls._from_points(p0, p0 + s)

    @classmethod
    @functools.cache
    def EMPTY(cls) -> Self:
        return cls._from_points(IntPoint(_INT_MAX, _INT_MAX), IntPoint(_INT_MIN, _INT_MIN))

    def is_empty(self) -> bool:
        if self is IntRect.EMPTY():
            return True
        return self.top == _INT_MAX and self.left == _INT_MAX and self.bottom == _INT_MIN and self.right == _INT_MIN

    def as_int(self) -> IntRect:
        return self

    def as_outer_int(self) -> IntRect:
        return self

    def as_inner_int(self) -> IntRect:
        return self

    def to_shape(self) -> tuple[int, int]:
        r = self.view(np.ndarray)
        return (int(abs(r[1, 0] - r[0, 0])), int(abs(r[1, 1] - r[0, 1])))

    @property
    def shape(self) -> tuple[Literal[2], Literal[2]]:  # type: ignore
        warnings.warn(
            "IntRect.shape used to get the sizes of the rectangle, it now returns the shape of the underlying array (i.e. (2,2)). Use IntRect.to_shape() to get the sizes instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return super().shape

    @overload
    def grid_indices(
        self, dtype: type[np.integer[Any] | int] = np.int64, exclude_bottom_right: bool = False
    ) -> IntPointMap[Any, Any]: ...
    @overload
    def grid_indices(self, dtype: type[np.float32], exclude_bottom_right: bool = False) -> VectorMap[Any, Any]: ...
    @overload
    def grid_indices(
        self, dtype: type[np.float64 | float], exclude_bottom_right: bool = False
    ) -> PointMap[Any, Any]: ...
    def grid_indices(
        self, dtype: npt.DTypeLike = np.int64, exclude_bottom_right: bool = False
    ) -> _BasePointMap[Any, Any, Any, Any, Any]:
        y1, x1 = self.top_left.floor()
        y2, x2 = self.bottom_right.ceil() - (1 if exclude_bottom_right else 0)
        target_cls = _BasePointMap.by_dtype(dtype)
        yy, xx = np.meshgrid(
            np.arange(y1, y2, dtype=target_cls._DTYPE),
            np.arange(x1, x2, dtype=target_cls._DTYPE),
            indexing="ij",
            copy=False,
            sparse=False,
        )
        return np.stack((yy, xx), axis=-1).view(target_cls)

    def slice(self, exclude_bottom_right: bool = False) -> tuple[slice, slice]:
        offset = 1 if exclude_bottom_right else 0
        return slice(self.top, self.bottom - offset), slice(self.left, self.right - offset)

    def crop_pad_image[T: np.generic](
        self,
        image: npt.NDArray[T],
        origin: IntPointLikeStrict | None = None,
        *,
        channel_last: bool = False,
        copy: bool = True,
    ) -> npt.NDArray[T]:
        if channel_last and image.ndim == 3:
            image = image.transpose(2, 0, 1)

        src_domain = IntRect(image.shape[-2:])
        if origin is not None:
            src_domain = src_domain - IntPoint.as_point(origin)
        src_slice, dst_slice = crop_pad_slices(src_domain, self, prefix_ellipsis=True)

        if copy or not src_domain.contains_rect(self):
            dst_image = np.zeros(image.shape[:-2] + self.to_shape(), dtype=image.dtype)
            dst_image[dst_slice] = image[src_slice]
        else:
            dst_image = image[src_slice]
        if channel_last and dst_image.ndim == 3:
            dst_image = dst_image.transpose(1, 2, 0)
        return dst_image


as_rect = Rect.as_rect
as_int_rect = IntRect.as_rect


def _has_float(obj: Any) -> bool:
    return minimal_dtype(obj) != np.dtype(np.int64)


@overload
def crop_pad_slices(
    src: IntRectLike, dst: IntRectLike, *, prefix_ellipsis: Literal[False] = False
) -> tuple[tuple[slice, slice], tuple[slice, slice]]: ...
@overload
def crop_pad_slices(
    src: IntRectLike, dst: IntRectLike, *, prefix_ellipsis: Literal[True]
) -> tuple[tuple[EllipsisType, slice, slice], tuple[EllipsisType, slice, slice]]: ...
def crop_pad_slices(
    src: IntRectLike, dst: IntRectLike, *, prefix_ellipsis: bool = False
) -> (
    tuple[tuple[slice, slice], tuple[slice, slice]]
    | tuple[tuple[EllipsisType, slice, slice], tuple[EllipsisType, slice, slice]]
):
    """Provide slices to crop/pad 2d matrix from the src domain to the dst domain.

    Parameters
    ----------
    src: Rect | Point | tuple[int, int] | tuple[int, int, int, int]
        The source domain as a rectangle or a shape. If only a shape is provided the origin of the source domain is assumed to be at (0, 0).

    dst: Rect | Point | tuple[int, int] | tuple[int, int, int, int]
        The destination domain as a rectangle or a shape. If only a shape is provided the origin of the destination domain is assumed to be at (0, 0).

    prefix_ellipsis: bool, optional
        If True, add an ellipsis at the beginning of the slices to support images with more than 2 dimensions.


    Returns
        -------
        A tuple of 2 tuples of slices, the first tuple is the slices to crop from the source domain, and the second tuple is the slices to pad into the destination domain.
        The slices are in the format (slice_y, slice_x) and can be used to index into a numpy array.

    Raises
    ------
    TypeError
        If the input is not a Rect or a tuple of 2 integers.
    """
    src_rect, dst_rect = IntRect.as_rect(src), IntRect.as_rect(dst)

    inter = src_rect & dst_rect
    if inter.is_empty():
        slices = (slice(0, 0), slice(0, 0)), (slice(0, 0), slice(0, 0))
    else:
        src_slice = (inter - src_rect.top_left).slice()
        dst_slice = (inter - dst_rect.top_left).slice()
        slices = src_slice, dst_slice

    return ((..., slices[0][0], slices[0][1]), (..., slices[1][0], slices[1][1])) if prefix_ellipsis else slices


type PointLikeStrict = Point | FloatPair
type IntPointLikeStrict = IntPoint | IntPairTuple | IntPair
type AnyPointLikeStrict = IntPointLikeStrict | PointLikeStrict | str | FloatPairTuple
type PointLike = AnyPointLikeStrict | npt.NDArray
type IntPointLike = IntPointLikeStrict | str | npt.NDArray


type FloatPointArrayLikeStrict = PointArray | list[Point] | list[PointLikeStrict] | FloatPairArray
type PointArrayLikeStrict = (
    FloatPointArrayLikeStrict | list[FloatPairTuple] | list[IntPoint] | list[IntPairTuple] | list[PointLike]
)
type PointArrayLike = PointArrayLikeStrict | npt.NDArray | PointLike
type IntPointArrayLikeStrict = (
    IntPointArray | list[IntPoint] | list[IntPairTuple] | list[IntPointLikeStrict] | IntPairArray
)
type IntPointArrayLike = IntPointArrayLikeStrict | IntPointLikeStrict | npt.NDArray

type PointMapLikeStrict = PointMap[Any, Any] | Sequence[Sequence[PointLike]] | npt.NDArray[np.floating | np.integer]
type PointMapLike = PointMapLikeStrict | PointArrayLike | npt.NDArray
type IntPointMapLikeStrict = IntPointMap[Any, Any] | Sequence[Sequence[IntPointLikeStrict]] | npt.NDArray[np.integer]
type IntPointMapLike = IntPointMapLikeStrict | IntPointArrayLike | npt.NDArray
type VectorMapLikeStrict = VectorMap[Any, Any] | Sequence[Sequence[PointLike]] | npt.NDArray[np.float32]
type VectorMapLike = VectorMapLikeStrict | PointMapLikeStrict | PointArrayLike | npt.NDArray


type IntRectLike = (
    IntRect | tuple[IntPointLikeStrict, IntPointLikeStrict] | tuple[int, int, int, int] | npt.NDArray[np.integer[Any]]
)
type RectLike = Rect | IntRectLike | tuple[PointLike, PointLike] | tuple[float, float, float, float] | npt.NDArray[Any]


ABSENT = Point(np.nan, np.nan)  # Sentinel value for "absent" point (e.g., no intersection)

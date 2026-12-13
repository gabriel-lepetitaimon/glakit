from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from glakit.geometry import (
    IntPoint,
    IntPointArray,
    IntPointMap,
    IntRect,
    Point,
    PointArray,
    PointMap,
    Rect,
    VectorMap,
    as_int_point_map,
    as_point_map,
    as_vector_map,
    crop_pad_slices,
)

# =====================================================================
# Tests for Point and IntPoint
# =====================================================================


class TestPoint:
    def test_creation_and_properties(self):
        p1 = Point(1.5, 2.5)
        assert isinstance(p1, Point)
        assert p1.y == 1.5
        assert p1.x == 2.5
        assert p1.tuple == (1.5, 2.5)
        assert p1.xy == (2.5, 1.5)
        assert p1[0] == 1.5
        assert p1[1] == 2.5
        assert str(p1) == "(1.5, 2.5)"

    def test_creation_from_pointlike(self):
        assert Point((1, 2)) == Point(1.0, 2.0)
        assert Point("(3.5, 4.5)") == Point(3.5, 4.5)
        assert Point(np.array([5, 6])) == Point(5.0, 6.0)

        with pytest.raises(TypeError):
            assert Point(7)  # type: ignore
        with pytest.raises(TypeError):
            Point((1, 2), 3)  # type: ignore
        with pytest.raises(TypeError):
            Point("invalid")
        with pytest.raises(TypeError):
            Point("(a, b)")
        with pytest.raises(TypeError):
            Point((1j, 0))  # type: ignore

    def test_as_point_allow_scalar(self):
        # Par défaut (allow_scalar=False), un scalaire est rejeté
        with pytest.raises(TypeError):
            Point.as_point(5)  # type: ignore
        with pytest.raises(TypeError):
            Point.as_point(2.5)  # type: ignore

        # Avec allow_scalar=True, un scalaire numérique crée (s, s)
        p_int = Point.as_point(5, allow_scalar=True)
        assert type(p_int) is Point
        assert p_int == Point(5.0, 5.0)

        p_float = Point.as_point(2.5, allow_scalar=True)
        assert type(p_float) is Point
        assert p_float == Point(2.5, 2.5)

        # Les booléens et chaînes restent rejetés même avec allow_scalar=True
        with pytest.raises(TypeError):
            Point.as_point(True, allow_scalar=True)
        with pytest.raises(TypeError):
            Point.as_point("5", allow_scalar=True)

    def test_immutability_and_hash(self):
        p = Point(1.0, 2.0)
        with pytest.raises(ValueError):
            p[0] = 10.0  # type: ignore
        with pytest.raises(TypeError):
            p += (1.0, 1.0)  # type: ignore

        s = {Point(1.0, 2.0), Point(1.0, 2.0), Point(3.0, 4.0)}
        assert len(s) == 2
        assert Point(1.0, 2.0) in s

    def test_copy_and_equality(self):
        p1 = Point(1.5, 2.5)
        p2 = Point(p1)
        assert p1 == p2
        assert p1 is not p2

        p3 = p2.copy()
        assert isinstance(p3, np.ndarray) and not isinstance(p3, Point)
        assert p1 == p3

        p4 = Point(1.5, 2.6)
        assert p1 != p4

    def test_arithmetic_and_ufuncs(self):
        p = Point(2.0, 1.0)
        res_tuple = p + (3, 4)
        assert isinstance(res_tuple, Point)
        assert res_tuple == Point(5.0, 5.0)

        res_rtuple = (3, 4) + p
        assert isinstance(res_rtuple, Point)
        assert res_rtuple == Point(5.0, 5.0)

        res_arr = p + np.array([2, 1])
        assert isinstance(res_arr, Point)
        assert res_arr == Point(4.0, 2.0)

        res_str = p + "(1.5, 2.5)"
        assert isinstance(res_str, Point)
        assert res_str == Point(3.5, 3.5)

        assert (p * 3) == Point(6.0, 3.0)
        assert (-p) == Point(-2.0, -1.0)

        # Slicing should downgrade to 1D ndarray
        sl = p[:1]
        assert not isinstance(sl, Point)
        assert isinstance(sl, np.ndarray)
        assert sl.shape == (1,)

    def test_geometry_methods(self):
        p = Point(3.0, 4.0)
        assert p.norm == 5.0
        assert math.isclose(p.normalized().norm, 1.0)
        assert Point.origin().normalized() == Point(0.0, 0.0)

        assert Point(1.0, 0.0).rot90() == Point(0.0, 1.0)
        assert Point(1.0, 0.0).rotate(90, mode="deg") == Point(0.0, 1.0)
        assert Point(1.0, 0.0).rotate(math.pi / 2, mode="rad") == Point(0.0, 1.0)

        assert Point(2.0, 3.0).cross((4.0, 5.0)) == 3.0 * 4.0 - 2.0 * 5.0
        assert Point(2.0, 3.0).point_dot((4.0, 5.0)) == 3.0 * 5.0 + 2.0 * 4.0

        assert Point(1.2, 2.8).floor() == IntPoint(1, 2)
        assert Point(1.2, 2.8).ceil() == IntPoint(2, 3)
        assert Point(1.2, 2.8).as_int() == IntPoint(1, 3)

        clipped = Point(15.0, -5.0).clip_to(Rect((0, 0), (10, 10)))
        assert clipped == Point(10.0, 0.0)

    def test_distance(self):
        p = Point(0.0, 0.0)
        d_single = p.distance((3.0, 4.0))
        assert isinstance(d_single, float)
        assert d_single == 5.0

        pts = PointArray([(3.0, 4.0), (6.0, 8.0)])
        d_arr = p.distance(pts)
        assert isinstance(d_arr, np.ndarray)
        np.testing.assert_allclose(d_arr, [5.0, 10.0])

    def test_round_ceil_floor(self):
        p = Point(1.24, 2.76)
        assert p.floor() == IntPoint(1, 2) and isinstance(p.floor(), IntPoint)
        assert p.ceil() == IntPoint(2, 3) and isinstance(p.ceil(), IntPoint)
        assert p.round() == IntPoint(1, 3) and isinstance(p.round(), IntPoint)
        assert p.round(0) == IntPoint(1, 3) and isinstance(p.round(0), IntPoint)
        assert p.round(-1) == IntPoint(0, 0) and isinstance(p.round(-1), IntPoint)

        p_dec = p.round(1)
        assert isinstance(p_dec, Point)
        assert p_dec == Point(1.2, 2.8)
        with pytest.raises(ValueError):
            p_dec[0] = 0.0  # type: ignore

        with pytest.raises(TypeError):
            p.round(out=np.empty(2))  # type: ignore

        # IntPoint -> retourne self
        ip = IntPoint(3, 4)
        assert ip.floor() is ip
        assert ip.ceil() is ip
        assert ip.round() is ip
        assert ip.round(2) is ip


class TestIntPoint:
    def test_creation_and_promotion(self):
        ip = IntPoint(2, 3)
        assert isinstance(ip, IntPoint)
        assert ip.dtype == np.int64
        assert ip.y == 2
        assert ip.x == 3
        assert isinstance(ip.y, int)

        # Int + Int -> IntPoint
        res_int = ip + (4, 5)
        assert isinstance(res_int, IntPoint)
        assert res_int == IntPoint(6, 8)

        # Int + Float -> Point
        res_float = ip + (0.5, 1.5)
        assert isinstance(res_float, Point)
        assert res_float == Point(2.5, 4.5)

        # True division -> Point
        res_div = ip / 2
        assert isinstance(res_div, Point)
        assert res_div == Point(1.0, 1.5)

        # Floor division with int -> IntPoint
        res_fdiv = IntPoint(5, 7) // 2
        assert isinstance(res_fdiv, IntPoint)
        assert res_fdiv == IntPoint(2, 3)

        assert ip.rot90() == IntPoint(-3, 2)
        assert isinstance(ip.rot90(), IntPoint)

    def test_creation_intpointlike(self):
        ip1 = IntPoint((1, 2))
        assert isinstance(ip1, IntPoint)
        assert ip1.y == 1
        assert ip1.x == 2

        ip2 = IntPoint("(3, 4)")
        assert isinstance(ip2, IntPoint)
        assert ip2.y == 3
        assert ip2.x == 4

        ip3 = IntPoint(np.array([5, 6]))
        assert isinstance(ip3, IntPoint)
        assert ip3.y == 5
        assert ip3.x == 6

        with pytest.raises(TypeError):
            IntPoint((1.5, 2.5))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            IntPoint("(1.5, 2.5)")

    def test_as_point_allow_scalar(self):
        with pytest.raises(TypeError):
            IntPoint.as_point(5)  # type: ignore

        ip = IntPoint.as_point(5, allow_scalar=True)
        assert type(ip) is IntPoint
        assert ip == IntPoint(5, 5)

        # Un flottant fractionnaire reste rejeté pour IntPoint
        with pytest.raises(TypeError):
            IntPoint.as_point(2.5, allow_scalar=True)  # type: ignore


# =====================================================================
# Tests for PointArray and IntPointArray
# =====================================================================


class TestPointArray:
    def test_creation_indexing_and_mutation(self):
        pts = PointArray([(1, 2), "(3.5, 4.5)", Point(5, 6)])
        assert isinstance(pts, PointArray)
        assert pts.shape == (3, 2)
        np.testing.assert_allclose(pts.y, [1.0, 3.5, 5.0])
        np.testing.assert_allclose(pts.x, [2.0, 4.5, 6.0])

        # Row indexing yields immutable Point
        p0 = pts[0]
        assert isinstance(p0, Point)
        assert p0 == Point(1.0, 2.0)

        # Slicing yields PointArray
        sub = pts[1:]
        assert isinstance(sub, PointArray)
        assert sub.shape == (2, 2)

        # Iteration yields Points
        items = list(pts)
        assert len(items) == 3
        assert all(isinstance(it, Point) for it in items)

        # PointArray is mutable
        pts[0] = "(9, 10)"
        assert pts[0] == Point(9.0, 10.0)

        # Invalid creation and mutation
        with pytest.raises(TypeError):
            PointArray(["(a, 2)", (3.5j, 4.5)])
        with pytest.raises(TypeError):
            pts[0] = (1.5j, 2.5)  # type: ignore

    def test_artihmetic_and_ufuncs(self):
        pts = PointArray([(1, 2), (3, 4)])
        res_tuple = pts + (1, 1)
        assert isinstance(res_tuple, PointArray)
        np.testing.assert_allclose(res_tuple, [[2.0, 3.0], [4.0, 5.0]])

        res_arr = pts + np.array([[1, 1], [2, 2]])
        assert isinstance(res_arr, PointArray)
        np.testing.assert_allclose(res_arr, [[2.0, 3.0], [5.0, 6.0]])

        pts /= 2
        pts *= np.array([[2], [1]])
        assert isinstance(pts, PointArray)
        np.testing.assert_allclose(pts, [[1.0, 2.0], [1.5, 2.0]])

    def test_copy_and_equality(self):
        pts1 = PointArray([(1, 2), (3, 4)])
        pts2 = PointArray(pts1)
        assert np.all(pts1 == pts2)
        assert pts1 is not pts2

        pts3 = pts2.copy()
        assert isinstance(pts3, PointArray)
        assert np.all(pts1 == pts3)
        assert pts1 is not pts3

        pts4 = PointArray([(1, 2), (3, 5)])
        assert np.any(pts1 != pts4)

    def test_vectorized_ops_and_distance(self):
        pts = PointArray([(0, 0), (3, 4)])
        shifted = pts + (1, 2)
        assert isinstance(shifted, PointArray)
        assert shifted[1] == Point(4.0, 6.0)

        d1 = pts.distance((3, 4))
        np.testing.assert_allclose(d1, [5.0, 0.0])

        d2 = pts.distance(PointArray([(0, 0), (6, 8)]))
        assert d2.shape == (2, 2)
        np.testing.assert_allclose(d2, [[0.0, 10.0], [5.0, 5.0]])

        d3 = pts.distance_matrix()
        assert d3.shape == (2, 2)
        np.testing.assert_allclose(d3, [[0.0, 5.0], [5.0, 0.0]])

        d4 = pts.distance_matrix(PointArray([(0, 0), (6, 8), (3, 4)]))
        assert d4.shape == (2, 3)
        np.testing.assert_allclose(d4, [[0.0, 10.0, 5.0], [5.0, 5.0, 0.0]])

    def test_promotion(self):
        p = Point(1.0, 2.0)
        arr = PointArray([[1.0, 2.0], [3.0, 4.0]])
        assert isinstance(p + arr, PointArray)
        assert isinstance(arr + p, PointArray)

    def test_transpose_downgrades_to_ndarray(self):
        pts = PointArray([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)])

        t1 = pts.T
        assert type(t1) is np.ndarray
        assert t1.shape == (2, 3)
        assert t1.dtype == np.float64
        assert np.shares_memory(t1, pts)
        np.testing.assert_allclose(t1, [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])

        t2 = pts.transpose()
        assert type(t2) is np.ndarray
        assert t2.shape == (2, 3)
        assert np.shares_memory(t2, pts)

        # Transpose with explicit axes (1, 0) also yields raw ndarray of shape (2, 3)
        t3 = pts.transpose(1, 0)
        assert type(t3) is np.ndarray
        assert t3.shape == (2, 3)

    def test_advanced_indexing_return_types(self):
        pts = PointArray([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)])

        # Single-axis slicing & fancy indexing preserve PointArray
        assert isinstance(pts[1:3], PointArray) and pts[1:3].shape == (2, 2)
        assert isinstance(pts[[0, 2]], PointArray) and pts[[0, 2]].shape == (2, 2)
        mask = np.array([True, False, True, False])
        assert isinstance(pts[mask], PointArray) and pts[mask].shape == (2, 2)
        assert isinstance(pts[...], PointArray) and pts[...].shape == (4, 2)
        assert isinstance(pts[..., :], PointArray) and pts[..., :].shape == (4, 2)

        # Scalar 2D indexing yields float scalar
        val = pts[1, 0]
        assert isinstance(val, (float, np.floating))
        assert val == 3.0

        # Column / row slice 2D indexing downgrades to 1D ndarray
        col_y = pts[:, 0]
        assert type(col_y) is np.ndarray and col_y.shape == (4,)
        row_1 = pts[1, :]
        assert type(row_1) is np.ndarray and row_1.shape == (2,)

        # 2D slice indexing preserves PointArray when width remains 2, downgrades otherwise
        sub_2d = pts[1:3, :]
        assert isinstance(sub_2d, PointArray) and sub_2d.shape == (2, 2)
        narrow = pts[1:3, :1]
        assert type(narrow) is np.ndarray and narrow.shape == (2, 1)

        # Adding a None axis promotes to PointMap
        pm_row = pts[None]
        assert isinstance(pm_row, PointMap) and pm_row.shape == (1, 4, 2)
        pm_col = pts[:, None]
        assert isinstance(pm_col, PointMap) and pm_col.shape == (4, 1, 2)

    def test_round_ceil_floor(self):
        pts = PointArray([(1.24, 2.76), (-1.6, 3.1)])

        fl = pts.floor()
        assert isinstance(fl, IntPointArray) and fl.dtype == np.int64
        np.testing.assert_array_equal(fl, [[1, 2], [-2, 3]])

        cl = pts.ceil()
        assert isinstance(cl, IntPointArray) and cl.dtype == np.int64
        np.testing.assert_array_equal(cl, [[2, 3], [-1, 4]])

        rd0 = pts.round()
        assert isinstance(rd0, IntPointArray) and rd0.dtype == np.int64
        np.testing.assert_array_equal(rd0, [[1, 3], [-2, 3]])

        rd1 = pts.round(1)
        assert isinstance(rd1, PointArray) and rd1.dtype == np.float64
        np.testing.assert_allclose(rd1, [[1.2, 2.8], [-1.6, 3.1]])

        # Support de out=
        out = np.empty((2, 2), dtype=np.float64)
        ret = pts.round(1, out=out)
        assert ret is out
        np.testing.assert_allclose(out, [[1.2, 2.8], [-1.6, 3.1]])

        # IntPointArray -> copie IntPointArray
        ipts = IntPointArray([(1, 2), (3, 4)])
        assert isinstance(ipts.floor(), IntPointArray) and np.shares_memory(ipts.floor(), ipts) is False
        assert isinstance(ipts.ceil(), IntPointArray)
        assert isinstance(ipts.round(), IntPointArray)

    def test_concat_and_concatenate(self):
        pts1 = PointArray([(1.0, 2.0), (3.0, 4.0)])
        pts2 = PointArray([(5.0, 6.0)])

        # Instance concat avec PointArray, Point, tuple et séquence
        merged = pts1.concat(pts2, Point(7.0, 8.0), (9.0, 10.0), [(11.0, 12.0)])
        assert isinstance(merged, PointArray) and merged.dtype == np.float64
        assert merged.shape == (6, 2)
        np.testing.assert_allclose(
            merged,
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
        )

        # concat() sans arguments retourne une copie indépendante
        clone = pts1.concat()
        assert isinstance(clone, PointArray) and clone is not pts1
        assert not np.shares_memory(clone, pts1)
        np.testing.assert_allclose(clone, pts1)

        # Classmethod concatenate avec un itérable (générateur) et un itérable vide
        gen = (p for p in [pts1, (5.0, 6.0)])
        from_gen = PointArray.concatenate(gen)
        assert isinstance(from_gen, PointArray) and from_gen.shape == (3, 2)

        empty = PointArray.concatenate([])
        assert isinstance(empty, PointArray) and empty.shape == (0, 2)

    def test_bool_truthiness(self):
        assert not PointArray.empty()
        assert not PointArray([])
        assert bool(PointArray([(1.0, 2.0)]))
        assert bool(PointArray([(1.0, 2.0), (3.0, 4.0)]))

    def test_reductions_along_points_axis(self):
        arr = PointArray([[1.0, 2.0], [3.0, 6.0]])  # shape (2, 2) pour tester l'ambiguïté

        for ax in (0, -2):
            assert type(arr.mean(axis=ax)) is Point
            assert arr.mean(axis=ax) == Point(2.0, 4.0)

            assert type(arr.std(axis=ax)) is Point
            assert arr.std(axis=ax) == Point(1.0, 2.0)

            assert type(arr.var(axis=ax)) is Point
            assert arr.var(axis=ax) == Point(1.0, 4.0)

            assert type(arr.sum(axis=ax)) is Point
            assert arr.sum(axis=ax) == Point(4.0, 8.0)

    def test_reductions_along_coord_axis_and_global(self):
        arr = PointArray([[1.0, 3.0], [2.0, 6.0]])

        for ax in (1, -1):
            m = arr.mean(axis=ax)
            assert type(m) is np.ndarray
            assert not isinstance(m, Point)
            np.testing.assert_allclose(m, [2.0, 4.0])

            s = arr.sum(axis=ax)
            assert type(s) is np.ndarray
            assert not isinstance(s, Point)
            np.testing.assert_allclose(s, [4.0, 8.0])

        assert np.isscalar(arr.mean())
        assert np.isscalar(arr.std())
        assert np.isscalar(arr.var())
        assert np.isscalar(arr.sum())

    def test_reductions_keepdims_and_out(self):
        arr = PointArray([[1.0, 2.0], [3.0, 4.0]])

        res_kd = arr.mean(axis=0, keepdims=True)
        assert type(res_kd) is np.ndarray
        assert res_kd.shape == (1, 2)

        out = np.empty(2, dtype=np.float64)
        res_out = arr.sum(axis=0, out=out)
        assert res_out is out
        assert type(res_out) is np.ndarray

        pts = PointArray([[1.0, 2.0], [3.0, 6.0]])
        assert type(np.mean(pts, axis=0)) is Point
        assert np.mean(pts, axis=0) == pts.mean(axis=0)
        assert type(np.sum(pts, axis=0)) is Point


class TestIntPointArray:
    def test_creation_and_promotion(self):
        ipts = IntPointArray([(1, 2), (3, 4)])
        assert isinstance(ipts, IntPointArray)
        assert ipts.dtype == np.int64
        assert isinstance(ipts[0], IntPoint)

        # Invalid creation and mutation
        with pytest.raises(TypeError):
            IntPointArray([(1, 2), (3.5, 4.5)])
        with pytest.raises(TypeError):
            ipts[0] = (1.5, 2.5)  # type: ignore
        with pytest.raises(TypeError):
            ipts[0] = Point(1.5, 2.5)  # type: ignore

        # Int + Int -> IntPointArray
        res_int = ipts + (10, 20)
        assert isinstance(res_int, IntPointArray)
        assert res_int[0] == IntPoint(11, 22)

        # Int + Float -> PointArray
        res_float = ipts + (0.5, 0.5)
        assert isinstance(res_float, PointArray)
        assert res_float[0] == Point(1.5, 2.5)

    def test_transpose_and_indexing_types(self):
        ipts = IntPointArray([(1, 2), (3, 4), (5, 6)])

        t = ipts.T
        assert type(t) is np.ndarray
        assert t.shape == (2, 3)
        assert t.dtype == np.int64
        assert np.shares_memory(t, ipts)

        # Scalar 2D indexing yields int scalar
        assert ipts[2, 1] == 6

        # Column extraction yields 1D int64 ndarray
        col = ipts[:, 1]
        assert type(col) is np.ndarray and col.dtype == np.int64 and col.shape == (3,)

        # Adding None axis promotes to IntPointMap
        ipm = ipts[None, :]
        assert isinstance(ipm, IntPointMap) and ipm.shape == (1, 3, 2)

    def test_concat_and_concatenate_promotion(self):
        ipts1 = IntPointArray([(1, 2), (3, 4)])
        ipts2 = IntPointArray([(5, 6)])

        # Int + Int -> reste IntPointArray
        int_merged = ipts1.concat(ipts2, IntPoint(7, 8), (9, 10))
        assert isinstance(int_merged, IntPointArray) and int_merged.dtype == np.int64
        assert int_merged.shape == (5, 2)
        np.testing.assert_array_equal(int_merged, [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])

        int_cat = IntPointArray.concatenate([ipts1, (5, 6)])
        assert isinstance(int_cat, IntPointArray) and int_cat.dtype == np.int64

        # Int + Float -> promeut en PointArray (float64)
        float_merged = ipts1.concat(Point(5.5, 6.5))
        assert isinstance(float_merged, PointArray) and float_merged.dtype == np.float64
        np.testing.assert_allclose(float_merged, [[1.0, 2.0], [3.0, 4.0], [5.5, 6.5]])

        float_cat = IntPointArray.concatenate([ipts1, [(5.5, 6.5)]])
        assert isinstance(float_cat, PointArray) and float_cat.dtype == np.float64

        empty_int = IntPointArray.concatenate([])
        assert isinstance(empty_int, IntPointArray) and empty_int.shape == (0, 2)

    def test_bool_truthiness(self):
        assert not IntPointArray.empty()
        assert not IntPointArray([])
        assert bool(IntPointArray([(1, 2)]))
        assert bool(IntPointArray([(1, 2), (3, 4)]))

    def test_reductions_dtype_preservation(self):
        arr = IntPointArray([[1, 2], [3, 6]])

        # sum préserve IntPoint, tandis que mean/std/var promeuvent en Point
        tot = arr.sum(axis=0)
        assert type(tot) is IntPoint
        assert tot == IntPoint(4, 8)

        m = arr.mean(axis=0)
        assert type(m) is Point
        assert m == Point(2.0, 4.0)

        s = arr.std(axis=0)
        assert type(s) is Point

        v = arr.var(axis=0)
        assert type(v) is Point

        # axis=1 reste un ndarray
        tot_ax1 = arr.sum(axis=1)
        assert type(tot_ax1) is np.ndarray
        assert not isinstance(tot_ax1, IntPoint)


# =====================================================================
# Tests for Rect and IntRect
# =====================================================================
class TestPointMaps:
    # =========================================================================
    # 1. Construction, dtypes & zéro-copie
    # =========================================================================
    def test_zeros_and_dtypes(self) -> None:
        pm = PointMap.zeros((3, 4))
        ipm = IntPointMap.zeros((3, 4))
        vm = VectorMap.zeros((3, 4))

        assert pm.shape == (3, 4, 2) and pm.dtype == np.float64
        assert ipm.shape == (3, 4, 2) and ipm.dtype == np.int64
        assert vm.shape == (3, 4, 2) and vm.dtype == np.float32

    def test_as_map_zero_copy_when_matching_dtype(self) -> None:
        arr_f32 = np.ones((2, 3, 2), dtype=np.float32)
        arr_f64 = np.ones((2, 3, 2), dtype=np.float64)
        arr_i64 = np.ones((2, 3, 2), dtype=np.int64)

        vm = as_vector_map(arr_f32, copy=False)
        pm = as_point_map(arr_f64, copy=False)
        ipm = as_int_point_map(arr_i64, copy=False)

        assert isinstance(vm, VectorMap) and np.shares_memory(vm, arr_f32)
        assert isinstance(pm, PointMap) and np.shares_memory(pm, arr_f64)
        assert isinstance(ipm, IntPointMap) and np.shares_memory(ipm, arr_i64)

    def test_construction_from_nested_sequences(self) -> None:
        data = [[(0.5, 1.5), (2.0, 3.0)], [(4.5, 5.5), (6.0, 7.0)]]
        vm = VectorMap(data)
        pm = PointMap(data)

        assert isinstance(vm, VectorMap) and vm.dtype == np.float32
        assert isinstance(pm, PointMap) and pm.dtype == np.float64
        np.testing.assert_allclose(vm.ndarray, pm.ndarray)

    def test_int_point_map_rejects_fractional_floats(self) -> None:
        with pytest.raises(TypeError):
            IntPointMap([[(0.5, 1.5)]])

        # Des floats à valeur entière doivent en revanche être acceptés sans perte
        ipm = IntPointMap([[(1.0, 2.0), (3.0, 4.0)]])
        assert isinstance(ipm, IntPointMap) and ipm.dtype == np.int64

    def test_cross_conversions(self) -> None:
        pm = PointMap([[(1.2, 2.7), (-3.6, 4.1)]])

        vm = pm.as_vector()
        assert isinstance(vm, VectorMap) and vm.dtype == np.float32
        np.testing.assert_allclose(vm.ndarray, pm.ndarray, rtol=1e-6)

        ipm = vm.as_int()
        assert isinstance(ipm, IntPointMap) and ipm.dtype == np.int64
        np.testing.assert_array_equal(ipm.ndarray, np.array([[[1, 3], [-4, 4]]]))

        pm_back = ipm.as_float()
        assert isinstance(pm_back, PointMap) and pm_back.dtype == np.float64

    # =========================================================================
    # 2. Indexation, slicing, assignation & propriétés
    # =========================================================================
    def test_indexing_and_slicing(self) -> None:
        vm = VectorMap([[(1.0, 2.0), (3.0, 4.0)], [(5.0, 6.0), (7.0, 8.0)]])
        ipm = IntPointMap([[(1, 2), (3, 4)], [(5, 6), (7, 8)]])

        # Accès à un élément (y, x) -> Point / IntPoint
        pt = vm[0, 1]
        assert isinstance(pt, Point) and pt == Point(3.0, 4.0)
        ipt = ipm[0, 1]
        assert isinstance(ipt, IntPoint) and ipt == IntPoint(3, 4)

        # Accès à une ligne -> PointArray / IntPointArray
        row = vm[1]
        assert isinstance(row, PointArray) and row.shape == (2, 2)
        irow = ipm[1]
        assert isinstance(irow, IntPointArray) and irow.shape == (2, 2)

        # Slicing 2D -> conserve le type de Map
        sub_vm = vm[:, :1]
        assert isinstance(sub_vm, VectorMap) and sub_vm.shape == (2, 1, 2) and sub_vm.dtype == np.float32

        # Extraction d'une composante -> ndarray brut 2D
        assert type(vm.y) is np.ndarray and vm.y.dtype == np.float32
        assert type(vm.x) is np.ndarray and vm.x.dtype == np.float32
        assert type(vm[..., 0]) is np.ndarray

    def test_item_assignment(self) -> None:
        vm = VectorMap.zeros((2, 2))
        vm[0, 0] = (1.5, 2.5)
        vm[1] = [(3.0, 4.0), (5.0, 6.0)]
        assert vm.dtype == np.float32
        assert vm[0, 0] == Point(1.5, 2.5)
        assert vm[1, 1] == Point(5.0, 6.0)

        ipm = IntPointMap.zeros((2, 2))
        ipm[0, 0] = (2, 3)
        assert ipm[0, 0] == IntPoint(2, 3)

        with pytest.raises(TypeError):
            ipm[0, 1] = (1.5, 2.5)  # type: ignore

    def test_flatten_as_array(self) -> None:
        vm = VectorMap.zeros((3, 4))
        flat = vm.as_array()
        assert isinstance(flat, PointArray)
        assert flat.shape == (12, 2)

    # =========================================================================
    # 3. Règles de promotion arithmétique (IntPointMap < VectorMap < PointMap)
    # =========================================================================
    def test_vector_map_preserves_float32_with_scalars_and_tuples(self) -> None:
        vm = VectorMap([[(1.0, 2.0), (3.0, 4.0)]])

        # Scalaires Python (int & float) -> doit rester VectorMap (float32)
        res_mul_int = vm * 2
        res_mul_float = vm * 0.5
        res_div = vm / 2
        res_add_scalar = vm + 1.5
        res_rsub = 10.0 - vm

        for res in (res_mul_int, res_mul_float, res_div, res_add_scalar, res_rsub):
            assert isinstance(res, VectorMap)
            assert res.dtype == np.float32

        # Tuples/listes de littéraux Python -> doit rester VectorMap (float32)
        res_tuple = vm + (0.5, 1.5)
        res_list = vm - [(0.5, 0.5), (1.5, 1.5)]
        assert isinstance(res_tuple, VectorMap) and res_tuple.dtype == np.float32
        assert isinstance(res_list, VectorMap) and res_list.dtype == np.float32
        np.testing.assert_allclose(res_tuple.ndarray, np.array([[[1.5, 3.5], [3.5, 5.5]]], dtype=np.float32))

    def test_arithmetic_promotion_hierarchy(self) -> None:
        ipm = IntPointMap([[(1, 2), (3, 4)]])
        vm = VectorMap([[(0.5, 0.5), (1.5, 1.5)]])
        pm = PointMap([[(10.0, 20.0), (30.0, 40.0)]])

        # IntPointMap + IntPointMap -> IntPointMap
        r_ii = ipm + ipm
        assert isinstance(r_ii, IntPointMap) and r_ii.dtype == np.int64

        # IntPointMap + (0.5, 1.5) -> PointMap (float64)
        r_if = ipm + (0.5, 1.5)
        assert isinstance(r_if, PointMap) and r_if.dtype == np.float64

        # VectorMap + IntPointMap -> PointMap (float32)
        r_vi = vm + ipm
        assert isinstance(r_vi, PointMap) and r_vi.dtype == np.float64

        # VectorMap + VectorMap -> VectorMap (float32)
        r_vv = vm + vm
        assert isinstance(r_vv, VectorMap) and r_vv.dtype == np.float32

        # VectorMap + Point (explicit float64) -> PointMap (float64)
        r_vpt = vm + Point(1.0, 2.0)
        assert isinstance(r_vpt, PointMap) and r_vpt.dtype == np.float64

        # VectorMap + PointMap -> PointMap (float64)
        r_vp = vm + pm
        assert isinstance(r_vp, PointMap) and r_vp.dtype == np.float64

        # Réduction sur un axe (axis=0) -> PointArray
        col_mean = np.mean(vm, axis=0)
        assert isinstance(col_mean, PointArray)

    # =========================================================================
    # 4. Opérations géométriques et vectorielles
    # =========================================================================
    def test_norm_angle_and_normalized(self) -> None:
        # Vecteurs (y, x): (3, 4) -> norme 5 ; (0, 0) -> vecteur nul ; (0, 2) -> angle 0
        vm = VectorMap([[(3.0, 4.0), (0.0, 0.0), (0.0, 2.0)]])

        n = vm.norm
        assert n.dtype == np.float32
        np.testing.assert_allclose(n, np.array([[5.0, 0.0, 2.0]], dtype=np.float32))

        ang = vm.angle()
        assert ang.dtype == np.float32
        np.testing.assert_allclose(ang[0, 2], 0.0)

        normed = vm.normalized()
        assert isinstance(normed, VectorMap) and normed.dtype == np.float32
        np.testing.assert_allclose(normed.ndarray, np.array([[[0.6, 0.8], [0.0, 0.0], [0.0, 1.0]]], dtype=np.float32))

        # Vérifie que PointMap.normalized() retourne bien un PointMap (float64)
        pm_normed = vm.as_float().normalized()
        assert isinstance(pm_normed, PointMap) and pm_normed.dtype == np.float64

    def test_dot_and_cross_products(self) -> None:
        # Vecteurs (y, x)
        v1 = VectorMap([[(0.0, 1.0), (1.0, 0.0)]])  # (y=0, x=1) et (y=1, x=0)
        v2 = VectorMap([[(1.0, 0.0), (1.0, 0.0)]])  # (y=1, x=0) et (y=1, x=0)

        # Produit scalaire : (0*1 + 1*0) = 0 ; (1*1 + 0*0) = 1
        dot = v1.dot_prod(v2)
        assert dot.dtype == np.float32
        np.testing.assert_allclose(dot, np.array([[0.0, 1.0]], dtype=np.float32))

        # Produit vectoriel 2D (x1*y2 - y1*x2) : (1*1 - 0*0) = 1 ; (0*1 - 1*0) = 0
        cross = v1.cross(v2)
        assert cross.dtype == np.float32
        np.testing.assert_allclose(cross, np.array([[1.0, 0.0]], dtype=np.float32))

    # =========================================================================
    # 5. Intégration Pydantic
    # =========================================================================
    def test_pydantic_validation_and_serialization(self) -> None:
        class FlowModel(BaseModel):
            vectors: VectorMap[Literal[2], Literal[2]]
            points: PointMap[Literal[2], Literal[2]]
            grid: IntPointMap[Literal[2], Literal[2]]

        payload = {
            "vectors": [[(0.5, 1.5), (2.0, 3.0)], [(4.0, 5.0), (6.0, 7.0)]],
            "points": [[(0.5, 1.5), (2.0, 3.0)], [(4.0, 5.0), (6.0, 7.0)]],
            "grid": [[(1, 2), (3, 4)], [(5, 6), (7, 8)]],
        }

        model = FlowModel.model_validate(payload)
        assert isinstance(model.vectors, VectorMap) and model.vectors.dtype == np.float32
        assert isinstance(model.points, PointMap) and model.points.dtype == np.float64
        assert isinstance(model.grid, IntPointMap) and model.grid.dtype == np.int64

        # Test serialization
        dumped = model.model_dump()
        assert dumped["grid"] == [[(1, 2), (3, 4)], [(5, 6), (7, 8)]]
        assert dumped["vectors"] == [[(0.5, 1.5), (2.0, 3.0)], [(4.0, 5.0), (6.0, 7.0)]]

        # Validation échoue si des floats fractionnaires sont passés à IntPointMap
        with pytest.raises(ValidationError):
            FlowModel.model_validate({**payload, "grid": [[(1.5, 2.0), (3, 4)], [(5, 6), (7, 8)]]})

    def test_broadcasting_pairwise_differences(self) -> None:
        pts = PointArray([(0.0, 0.0), (0.0, 3.0), (4.0, 0.0)])

        row_map = pts[None, :]  # PointMap[Literal, 3] -> shape (1, 3, 2)
        col_map = pts[:, None]  # PointMap[3, Literal] -> shape (3, 1, 2)
        assert isinstance(row_map, PointMap) and row_map.shape == (1, 3, 2)
        assert isinstance(col_map, PointMap) and col_map.shape == (3, 1, 2)

        # Broadcasting (1, 3, 2) - (3, 1, 2) -> PointMap de forme (3, 3, 2)
        diff_map = row_map - col_map
        assert isinstance(diff_map, PointMap)
        assert diff_map.shape == (3, 3, 2)

        # Matrice des distances 3x3 (triangle 3-4-5)
        dist_mat = diff_map.norm
        expected = np.array(
            [
                [0.0, 3.0, 4.0],
                [3.0, 0.0, 5.0],
                [4.0, 5.0, 0.0],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(dist_mat, expected)

    def test_transpose_downgrades_to_ndarray(self) -> None:
        vm = VectorMap.zeros((2, 3))
        pm = PointMap.zeros((2, 3))

        vm_t = vm.T
        assert type(vm_t) is np.ndarray
        assert vm_t.shape == (2, 3, 2)
        assert vm_t.dtype == np.float32
        assert np.shares_memory(vm_t, vm)

        pm_t = pm.transpose(1, 0, 2)
        assert type(pm_t) is np.ndarray
        assert pm_t.shape == (3, 2, 2)
        assert pm_t.dtype == np.float64
        assert np.shares_memory(pm_t, pm)

    def test_round_ceil_floor(self) -> None:
        vm = VectorMap([[(1.24, 2.76), (-1.6, 3.1)]])
        pm = PointMap([[(1.24, 2.76), (-1.6, 3.1)]])

        for m in (vm, pm):
            fl = m.floor()
            assert isinstance(fl, IntPointMap) and fl.dtype == np.int64
            np.testing.assert_array_equal(fl.ndarray, [[[1, 2], [-2, 3]]])

            cl = m.ceil()
            assert isinstance(cl, IntPointMap) and cl.dtype == np.int64
            np.testing.assert_array_equal(cl.ndarray, [[[2, 3], [-1, 4]]])

            rd0 = m.round()
            assert isinstance(rd0, IntPointMap) and rd0.dtype == np.int64
            np.testing.assert_array_equal(rd0.ndarray, [[[1, 3], [-2, 3]]])

        # decimals > 0 conserve le type et la précision (float32 vs float64)
        vm_rd1 = vm.round(1)
        assert isinstance(vm_rd1, VectorMap) and vm_rd1.dtype == np.float32
        np.testing.assert_allclose(vm_rd1.ndarray, np.array([[[1.2, 2.8], [-1.6, 3.1]]], dtype=np.float32))

        pm_rd1 = pm.round(1)
        assert isinstance(pm_rd1, PointMap) and pm_rd1.dtype == np.float64
        np.testing.assert_allclose(pm_rd1.ndarray, [[[1.2, 2.8], [-1.6, 3.1]]])

        # IntPointMap
        ipm = IntPointMap([[(1, 2), (3, 4)]])
        assert isinstance(ipm.round(), IntPointMap) and not np.shares_memory(ipm.round(), ipm)
        assert isinstance(ipm.ceil(), IntPointMap)
        assert isinstance(ipm.floor(), IntPointMap)

    def test_bool_truthiness(self) -> None:
        for cls in (PointMap, IntPointMap, VectorMap):
            assert not cls([])
            assert not cls.zeros((0, 3))
            assert not cls.zeros((3, 0))
            assert bool(cls.zeros((1, 1)))
            assert bool(cls.zeros((2, 3)))

    def test_reductions_spatial_axes(self):
        raw = np.arange(1.0, 9.0).reshape(2, 2, 2)  # shape (2, 2, 2) pour tester l'ambiguïté
        pm = PointMap(raw)

        # Réduction sur les deux axes spatiaux -> Point
        for axes in ((0, 1), (1, 0), (-3, -2), (-2, -3)):
            assert type(pm.mean(axis=axes)) is Point
            assert pm.mean(axis=axes) == Point(raw.mean(axis=(0, 1)))

            assert type(pm.std(axis=axes)) is Point
            assert pm.std(axis=axes) == Point(raw.std(axis=(0, 1)))

            assert type(pm.var(axis=axes)) is Point
            assert pm.var(axis=axes) == Point(raw.var(axis=(0, 1)))

            assert type(pm.sum(axis=axes)) is Point
            assert pm.sum(axis=axes) == Point(raw.sum(axis=(0, 1)))

        # Réduction sur un seul axe spatial -> PointArray
        for ax in (0, -3, 1, -2):
            m = pm.mean(axis=ax)
            assert type(m) is PointArray
            np.testing.assert_allclose(m.ndarray, raw.mean(axis=ax))

            s = pm.std(axis=ax)
            assert type(s) is PointArray
            np.testing.assert_allclose(s.ndarray, raw.std(axis=ax))

            v = pm.var(axis=ax)
            assert type(v) is PointArray
            np.testing.assert_allclose(v.ndarray, raw.var(axis=ax))

            tot = pm.sum(axis=ax)
            assert type(tot) is PointArray
            np.testing.assert_allclose(tot.ndarray, raw.sum(axis=ax))

    def test_reductions_coord_axis_keepdims_and_out(self):
        raw = np.arange(1.0, 9.0).reshape(2, 2, 2)
        pm = PointMap(raw)

        # Réduction incluant l'axe des coordonnées -> ndarray
        for axes in (2, -1, (0, 2), (1, -1)):
            m = pm.mean(axis=axes)
            assert type(m) is np.ndarray
            assert not isinstance(m, (Point, PointArray, PointMap))
            np.testing.assert_allclose(m, raw.mean(axis=axes))

            tot = pm.sum(axis=axes)
            assert type(tot) is np.ndarray
            assert not isinstance(tot, (Point, PointArray, PointMap))
            np.testing.assert_allclose(tot, raw.sum(axis=axes))

        # Global -> scalaire
        assert np.isscalar(pm.mean())
        assert np.isscalar(pm.sum())

        # keepdims=True -> ndarray
        res_kd = pm.mean(axis=(0, 1), keepdims=True)
        assert type(res_kd) is np.ndarray
        assert res_kd.shape == (1, 1, 2)

        # out=... -> buffer fourni
        out = np.empty((2, 2), dtype=np.float64)
        res_out = pm.mean(axis=0, out=out)
        assert res_out is out
        assert type(res_out) is np.ndarray

        pm = PointMap(np.arange(1.0, 9.0).reshape(2, 2, 2))
        assert type(np.mean(pm, axis=(0, 1))) is Point
        assert np.mean(pm, axis=(0, 1)) == pm.mean(axis=(0, 1))
        assert type(np.mean(pm, axis=0)) is PointArray
        assert np.array_equal(np.mean(pm, axis=0), pm.mean(axis=0))


class TestIntPointMaps:
    def test_reductions_dtype_preservation(self):
        raw = np.arange(1, 9).reshape(2, 2, 2)
        pm = IntPointMap(raw)

        # sum préserve IntPoint et IntPointArray
        tot_pt = pm.sum(axis=(0, 1))
        assert type(tot_pt) is IntPoint
        assert tot_pt == IntPoint(raw.sum(axis=(0, 1)))

        tot_arr = pm.sum(axis=0)
        assert type(tot_arr) is IntPointArray
        np.testing.assert_array_equal(tot_arr.ndarray, raw.sum(axis=0))

        # mean / std / var promeuvent en Point / PointArray
        assert type(pm.mean(axis=(0, 1))) is Point
        assert type(pm.mean(axis=1)) is PointArray
        assert type(pm.std(axis=0)) is PointArray
        assert type(pm.var(axis=(0, 1))) is Point

        # axis=2 reste un ndarray
        tot_ax2 = pm.sum(axis=2)
        assert type(tot_ax2) is np.ndarray
        assert not isinstance(tot_ax2, (IntPoint, IntPointArray, IntPointMap))


class TestVectorMaps:
    def test_reductions_promote_to_point_and_point_array(self):
        raw = np.arange(1.0, 9.0, dtype=np.float32).reshape(2, 2, 2)
        vm = VectorMap(raw)

        for method_name in ("mean", "std", "var", "sum"):
            res_pt = getattr(vm, method_name)(axis=(0, 1))
            assert type(res_pt) is Point
            assert res_pt.dtype == np.float64

            res_arr = getattr(vm, method_name)(axis=0)
            assert type(res_arr) is PointArray
            assert res_arr.dtype == np.float64

            res_nd = getattr(vm, method_name)(axis=2)
            assert type(res_nd) is np.ndarray


# =====================================================================
# Tests for Rect and IntRect
# =====================================================================


class TestRect:
    def test_creation_and_normalization(self):
        r = Rect((10, 20), (0, 5))
        assert isinstance(r, Rect)
        assert r.p0 == Point(10.0, 20.0)
        assert r.p1 == Point(0.0, 5.0)
        assert r.center == Point(5.0, 12.5)
        assert r.signed_sizes == Point(-10.0, -15.0)
        assert r.signed_h == -10.0
        assert r.signed_w == -15.0

        # Ensure top_left and bottom_right ensure positive sizes even if p0 and p1 are not ordered
        assert r.top_left == Point(0.0, 5.0)
        assert r.bottom_right == Point(10.0, 20.0)
        assert r.top_right == Point(0.0, 20.0)
        assert r.bottom_left == Point(10.0, 5.0)
        assert r.top == 0.0
        assert r.left == 5.0
        assert r.bottom == 10.0
        assert r.right == 20.0
        assert r.h == 10.0
        assert r.w == 15.0
        assert r.area == 150.0

        # Single PointLike creates Rect from origin (0, 0)
        r_single = Rect((10, 20))
        assert r_single == Rect((0, 0), (10, 20))

        # Flat 4-tuple
        assert Rect((1, 2, 3, 4)) == Rect((1, 2), (3, 4))

        # from_center
        rc = Rect.from_center((10, 20), (4, 6))
        assert rc == Rect((8, 17), (12, 23))

    def test_immutability_and_indexing(self):
        r = Rect((0, 0), (10, 20))
        with pytest.raises(TypeError):
            r[0] = (1, 1)  # type: ignore

        assert r[0] == Point(0.0, 0.0)
        assert r[1] == Point(10.0, 20.0)
        assert isinstance(r[0], Point)

        corners = r.corners()
        assert isinstance(corners, PointArray)
        assert corners.shape == (4, 2)

        # Transpose on Rect downgrades to raw (2, 2) ndarray
        rt = r.T
        assert type(rt) is np.ndarray
        assert rt.shape == (2, 2)
        assert np.shares_memory(rt, r)

    def test_copy_and_equality(self):
        r1 = Rect((0, 0), (10, 20))
        r2 = Rect(r1)
        assert r1 == r2
        assert r1 is not r2

        r3 = r2.copy()
        assert isinstance(r3, np.ndarray) and not isinstance(r3, Rect)
        assert r1 == r3

        r4 = Rect((0, 0), (10, 21))
        assert r1 != r4

    def test_set_operations_and_contains(self):
        r1 = Rect((0, 0), (10, 10))
        r2 = Rect((5, 5), (15, 15))

        inter = r1 & r2
        assert isinstance(inter, Rect)
        assert inter == Rect((5, 5), (10, 10))

        uni = r1 | r2
        assert isinstance(uni, Rect)
        assert uni == Rect((0, 0), (15, 15))

        # Union with empty Rect should return the other Rect
        assert uni | Rect.EMPTY() is uni

        # Disjoint intersection -> empty
        disjoint = r1 & Rect((20, 20), (30, 30))
        assert disjoint.is_empty()

        assert r1.contains((5, 5))
        assert not r1.contains((12, 5))
        assert r1.contains(Rect((2, 2), (8, 8)))
        assert not r1.contains(r2)

    def test_pad_crop_and_bounding_box(self):
        r = Rect((10, 20), (30, 40))
        assert r.pad(5) == Rect((5, 15), (35, 45))
        assert r.pad(2, 4) == Rect((8, 16), (32, 44))
        assert r.pad(1, 2, 3, 4) == Rect((9, 18), (33, 44))

        pts = PointArray([(5, 25), (15, 50), (35, 30)])
        cropped = r.crop(pts)
        assert cropped[0] == Point(10.0, 25.0)
        assert cropped[1] == Point(15.0, 40.0)
        assert cropped[2] == Point(30.0, 30.0)

        bbox = Rect.bounding_box(pts)
        assert bbox == Rect((5, 25), (35, 50))

    def test_round_ceil_floor(self):
        r = Rect((1.24, 2.76), (5.61, 8.19))

        fl = r.floor()
        assert isinstance(fl, IntRect) and fl == IntRect((1, 2), (5, 8))
        with pytest.raises(TypeError):
            fl[0] = (0, 0)  # type: ignore

        cl = r.ceil()
        assert isinstance(cl, IntRect) and cl == IntRect((2, 3), (6, 9))

        rd0 = r.round()
        assert isinstance(rd0, IntRect) and rd0 == IntRect((1, 3), (6, 8))

        rd1 = r.round(1)
        assert isinstance(rd1, Rect) and rd1 == Rect((1.2, 2.8), (5.6, 8.2))
        with pytest.raises(ValueError):
            rd1.ndarray[0, 0] = 0.0

        with pytest.raises(TypeError):
            r.round(out=np.empty((2, 2)))  # type: ignore

        # IntRect -> retourne self
        ir = IntRect((1, 2), (3, 4))
        assert ir.floor() is ir
        assert ir.ceil() is ir
        assert ir.round() is ir
        assert ir.round(2) is ir

    def test_bool_truthiness(self):
        assert not Rect.EMPTY()
        assert bool(Rect((0, 0), (10, 10)))
        assert bool(Rect((5, 5), (5, 5)))


class TestIntRect:
    def test_operations_and_promotion(self):
        ir1 = IntRect((0, 0), (10, 10))
        ir2 = IntRect((5, 5), (15, 15))

        assert isinstance(ir1, IntRect)
        assert ir1.dtype == np.int64
        assert isinstance(ir1.top_left, IntPoint)

        # IntRect + IntTuple -> IntRect
        shifted = ir1 + (2, 3)
        assert isinstance(shifted, IntRect)
        assert shifted == IntRect((2, 3), (12, 13))

        # IntRect + FloatTuple -> Rect
        shifted_f = ir1 + (0.5, 0.5)
        assert isinstance(shifted_f, Rect)
        assert shifted_f == Rect((0.5, 0.5), (10.5, 10.5))

        # IntRect / Int -> Rect
        divided = ir1 / 2
        assert isinstance(divided, Rect)
        assert divided == Rect((0.0, 0.0), (5.0, 5.0))

        # IntRect // Int -> IntRect
        fdivided = ir1 // 3
        assert isinstance(fdivided, IntRect)
        assert fdivided == IntRect((0, 0), (3, 3))

        # IntRect & IntRect -> IntRect
        inter_int = ir1 & ir2
        assert isinstance(inter_int, IntRect)
        assert inter_int == IntRect((5, 5), (10, 10))

        # IntRect & Rect -> Rect
        inter_mix = ir1 & Rect((2.5, 2.5), (8.5, 8.5))
        assert isinstance(inter_mix, Rect)
        assert inter_mix == Rect((2.5, 2.5), (8.5, 8.5))

        # Disjoint IntRect intersection -> IntRect.EMPTY()
        empty_inter = ir1 & IntRect((20, 20), (30, 30))
        assert isinstance(empty_inter, IntRect)
        assert empty_inter.is_empty()

    def test_image_slicing_and_crop_pad(self):
        img = np.arange(100, dtype=np.int32).reshape(10, 10)
        roi = IntRect((2, 3), (6, 8))

        # Direct slice
        sl = roi.slice()
        np.testing.assert_array_equal(img[sl], img[2:6, 3:8])

        # crop_pad_image with out-of-bounds padding
        padded_roi = IntRect((-2, -1), (4, 5))
        cropped_padded = padded_roi.crop_pad_image(img)
        assert cropped_padded.shape == (6, 6)
        # Top 2 rows and left 1 col should be zero-padded
        assert np.all(cropped_padded[:2, :] == 0)
        assert np.all(cropped_padded[:, :1] == 0)
        np.testing.assert_array_equal(cropped_padded[2:, 1:], img[0:4, 0:5])

        # Channel-last 3D image support
        img_hwc = np.ones((10, 10, 3), dtype=np.uint8)
        out_hwc = padded_roi.crop_pad_image(img_hwc, channel_last=True)
        assert out_hwc.shape == (6, 6, 3)
        assert np.all(out_hwc[:2, :, :] == 0)
        assert np.all(out_hwc[2:, 1:, :] == 1)

    def test_crop_pad_slices_helper(self):
        src = IntRect((0, 0), (10, 10))
        dst = IntRect((5, 5), (15, 15))
        src_sl, dst_sl = crop_pad_slices(src, dst, prefix_ellipsis=False)
        assert src_sl == (slice(5, 10), slice(5, 10))
        assert dst_sl == (slice(0, 5), slice(0, 5))

        src_el, dst_el = crop_pad_slices(src, dst, prefix_ellipsis=True)
        assert src_el == (..., slice(5, 10), slice(5, 10))
        assert dst_el == (..., slice(0, 5), slice(0, 5))

    def test_bool_truthiness(self):
        assert not IntRect.EMPTY()
        assert bool(IntRect((0, 0), (10, 10)))
        assert bool(IntRect((5, 5), (5, 5)))


class TestPydanticIntegration:
    def test_pydantic_validation_and_serialization(self):
        pydantic = pytest.importorskip("pydantic")

        class SceneAnnotation(pydantic.BaseModel):
            model_config = pydantic.ConfigDict(validate_assignment=True)
            pt: Point
            ipt: IntPoint
            pts: PointArray
            ipts: IntPointArray
            rect: Rect
            irect: IntRect

        ann = SceneAnnotation(
            pt="(1.5, 2.5)",  # type: ignore
            ipt=(3, 4),  # type: ignore
            pts=[(0.0, 1.0), (2.0, 3.0)],  # type: ignore
            ipts=[(10, 20), (30, 40)],  # type: ignore
            rect=(0.5, 1.5, 10.5, 20.5),  # type: ignore
            irect=(0, 0, 100, 200),  # type: ignore
        )

        assert isinstance(ann.pt, Point) and ann.pt == Point(1.5, 2.5)
        assert isinstance(ann.ipt, IntPoint) and ann.ipt == IntPoint(3, 4)
        assert isinstance(ann.pts, PointArray) and ann.pts.shape == (2, 2)
        assert isinstance(ann.ipts, IntPointArray) and ann.ipts.shape == (2, 2)
        assert isinstance(ann.rect, Rect) and ann.rect == Rect((0.5, 1.5), (10.5, 20.5))
        assert isinstance(ann.irect, IntRect) and ann.irect == IntRect((0, 0), (100, 200))

        # Model serialization
        data = ann.model_dump(mode="python")
        assert data["pt"] == (1.5, 2.5)
        assert data["ipt"] == (3, 4)
        assert data["pts"] == [[0.0, 1.0], [2.0, 3.0]]
        assert data["ipts"] == [[10, 20], [30, 40]]
        assert data["rect"] == ((0.5, 1.5), (10.5, 20.5))
        assert data["irect"] == ((0, 0), (100, 200))

        # JSON Schema generation (validation and serialization modes)
        val_schema = SceneAnnotation.model_json_schema(mode="validation")
        ser_schema = SceneAnnotation.model_json_schema(mode="serialization")

        for schema in (val_schema, ser_schema):
            assert set(schema["properties"].keys()) == {"pt", "ipt", "pts", "ipts", "rect", "irect"}

        # Validation mode exposes union ("anyOf") for Point/Rect and "array" for PointArray
        assert "anyOf" in val_schema["properties"]["pt"]
        assert "anyOf" in val_schema["properties"]["rect"]
        assert val_schema["properties"]["pts"]["type"] == "array"

        # Serialization mode exposes fixed-length arrays ("type": "array")
        ser_props = ser_schema["properties"]
        assert ser_props["pt"]["type"] == "array"
        assert ser_props["pt"]["minItems"] == 2 and ser_props["pt"]["maxItems"] == 2
        assert ser_props["rect"]["type"] == "array"
        assert ser_props["rect"]["minItems"] == 2 and ser_props["rect"]["maxItems"] == 2
        assert ser_props["pts"]["type"] == "array"

        # Round-trip JSON serialization
        json_data = ann.model_dump_json()
        reloaded = SceneAnnotation.model_validate_json(json_data)
        assert reloaded.pt == ann.pt
        assert reloaded.ipt == ann.ipt
        np.testing.assert_allclose(reloaded.pts, ann.pts)
        np.testing.assert_array_equal(reloaded.ipts, ann.ipts)
        assert reloaded.rect == ann.rect
        assert reloaded.irect == ann.irect

        # Validation error on invalid inputs
        with pytest.raises(pydantic.ValidationError):
            SceneAnnotation(
                pt="bad_point",  # type: ignore
                ipt=(3, 4),
                pts=[(0, 1)],
                ipts=[(1, 2)],
                rect=(0, 0, 1, 1),
                irect=(0, 0, 1, 1),
            )

        with pytest.raises(pydantic.ValidationError):
            ann.ipts = (1.5, 2.5)  # type: ignore


def test_runtime_warnings_point_to_caller():
    # 1. Division par zéro sur Point, PointArray, PointMap, Rect
    for obj in (
        Point(0.0, 0.0),
        PointArray([(0.0, 0.0), (1.0, 1.0)]),
        PointMap([[(0.0, 0.0), (1.0, 1.0)]]),
        Rect((0.0, 0.0), (1.0, 1.0)),
    ):
        with pytest.warns(RuntimeWarning, match="invalid value encountered in divide") as record:
            _ = obj / 0.0
        assert len(record) >= 1
        assert all(w.filename == __file__ for w in record), (
            f"{type(obj).__name__} / 0.0 emitted warnings at: "
            + ", ".join(f"{w.filename}:{w.lineno} ({w.message})" for w in record)
        )

    # 2. Cast de NaN vers int via round / ceil / floor / as_int
    nan_pt = Point(np.nan, np.nan)
    nan_arr = PointArray([(np.nan, np.nan)])
    nan_map = PointMap([[(np.nan, np.nan)]])
    nan_rect = Rect((np.nan, np.nan), (1.0, 1.0))

    cases = [
        ("Point.round", lambda: nan_pt.round()),
        ("Point.ceil", lambda: nan_pt.ceil()),
        ("Point.floor", lambda: nan_pt.floor()),
        ("PointArray.round", lambda: nan_arr.round()),
        ("PointArray.ceil", lambda: nan_arr.ceil()),
        ("PointArray.floor", lambda: nan_arr.floor()),
        ("PointArray.as_int", lambda: nan_arr.as_int()),
        ("PointMap.round", lambda: nan_map.round()),
        ("PointMap.ceil", lambda: nan_map.ceil()),
        ("PointMap.floor", lambda: nan_map.floor()),
        ("PointMap.as_int", lambda: nan_map.as_int()),
        ("Rect.round", lambda: nan_rect.round()),
        ("Rect.ceil", lambda: nan_rect.ceil()),
        ("Rect.floor", lambda: nan_rect.floor()),
    ]

    for label, call in cases:
        with pytest.warns(RuntimeWarning, match="invalid value encountered in cast") as record:
            call()
        assert len(record) == 1, f"{label}: expected 1 warning, got {len(record)}"
        assert record[0].filename == __file__, (
            f"{label} emitted warning at {record[0].filename}:{record[0].lineno} instead of {__file__}"
        )


if TYPE_CHECKING:
    from typing import Any, assert_type

    from glakit.typing import Float1DArray, Float2DArray, Int1DArray, Int2DArray

    def _check_static_typing() -> None:
        # 1. Point & IntPoint indexing
        p = Point(1.0, 2.0)
        ip = IntPoint(1, 2)
        assert_type(p[0], float)
        assert_type(ip[0], int)
        assert_type(p[:1], Float1DArray)
        assert_type(ip[:1], Int1DArray)
        assert_type(p[None], PointArray[Literal[1]])
        assert_type(ip[None], IntPointArray[Literal[1]])
        assert_type(p[:, None], Float2DArray[Literal[1, 2], Literal[1, 2]])
        assert_type(ip[:, None], Int2DArray[Literal[1, 2], Literal[1, 2]])
        assert_type(p[None, None], PointMap[Literal[1], Literal[1]])
        assert_type(ip[None, None], IntPointMap[Literal[1], Literal[1]])
        assert_type(Point.as_point((1, 2)), Point)
        assert_type(Point.as_point(5, allow_scalar=True), Point)
        assert_type(IntPoint.as_point((1, 2)), IntPoint)
        assert_type(IntPoint.as_point(5, allow_scalar=True), IntPoint)

        # 2. PointArray & IntPointArray indexing and .T
        pts: PointArray[Literal[3]] = PointArray([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)])
        ipts: IntPointArray[Literal[3]] = IntPointArray([(1, 2), (3, 4), (5, 6)])

        assert_type(pts[0], Point)
        assert_type(ipts[0], IntPoint)

        assert_type(pts[1:], PointArray[Any])
        assert_type(pts[[0, 2]], PointArray[Any])
        assert_type(pts[...], PointArray[Any])
        assert_type(pts[..., :], PointArray[Any])
        assert_type(pts[1:3, :], PointArray[Any])

        assert_type(pts[0, 1], float)
        assert_type(ipts[0, 1], int)
        assert_type(pts[:, 0], Float1DArray)
        assert_type(pts[0, :], Float1DArray)
        assert_type(ipts[:, 1], Int1DArray)

        assert_type(pts[None], PointMap[Any, Any])
        assert_type(pts[:, None], PointMap[Any, Any])
        assert_type(ipts[None, :], IntPointMap[Any, Any])

        # Transpose (.T) must not stay PointArray
        assert_type(pts.T, np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float64]])
        assert_type(ipts.T, np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.int64]])

        # 3. PointMap, IntPointMap & VectorMap indexing and .T
        pm: PointMap[Literal[2], Literal[3]] = PointMap.zeros((2, 3))
        ipm: IntPointMap[Literal[2], Literal[3]] = IntPointMap.zeros((2, 3))
        vm: VectorMap[Literal[2], Literal[3]] = VectorMap.zeros((2, 3))

        assert_type(pm[0], PointArray[Any])
        assert_type(ipm[0], IntPointArray[Any])
        assert_type(vm[0], PointArray[Any])
        assert_type(vm[:, 0], PointArray[Any])

        assert_type(pm[0, 1], Point)
        assert_type(ipm[0, 1], IntPoint)
        assert_type(vm[0, 1], Point)

        assert_type(pm[:, :2], PointMap[Any, Any])
        assert_type(vm[:, :2], VectorMap[Any, Any])

        assert_type(pm[0, 1, 0], float)
        assert_type(ipm[0, 1, 0], int)
        assert_type(vm[0, 1, 0], float)

        assert_type(pm[..., 0], np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float64]])
        assert_type(vm[..., 0], np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float32]])

        assert_type(pm.T, np.ndarray[tuple[Literal[2], Literal[3], Literal[2]], np.dtype[np.float64]])
        assert_type(vm.T, np.ndarray[tuple[Literal[2], Literal[3], Literal[2]], np.dtype[np.float32]])

        # 4. Arithmetic promotion hierarchy
        assert_type(ip + ip, IntPoint)
        assert_type(ip + p, Point)
        assert_type(ipts + ipts, IntPointArray[Literal[3]])
        assert_type(ipts + pts, PointArray[Literal[3]])
        assert_type(vm + vm, VectorMap[Any, Any])
        assert_type(vm + pm, PointMap[Any, Any])
        assert_type(ipm + ipm, IntPointMap[Any, Any])
        assert_type(ipm + pm, PointMap[Any, Any])
        assert_type(ipm + vm, PointMap[Any, Any])
        assert_type(vm + ipm, PointMap[Any, Any])
        assert_type(ip + 4, IntPoint)
        assert_type(ip + 4.5, Point)
        assert_type(pts / 4.0, PointArray[Literal[3]])
        assert_type(ipts + 4, IntPointArray[Literal[3]])
        assert_type(ipts + 4.5, PointArray[Literal[3]])
        assert_type(pm + 4.5, PointMap[Literal[2], Literal[3]])
        assert_type(vm + 4.5, VectorMap[Literal[2], Literal[3]])
        assert_type(ipm + 4, IntPointMap[Literal[2], Literal[3]])
        assert_type(ipm + 4.5, PointMap[Literal[2], Literal[3]])

        # 5. Rect & IntRect
        r = Rect((0.0, 0.0), (10.0, 10.0))
        ir = IntRect((0, 0), (10, 10))
        assert_type(r[0], Point)
        assert_type(ir[0], IntPoint)
        assert_type(r[0, 1], float)
        assert_type(ir[0, 1], int)
        assert_type(ir & ir, IntRect)
        assert_type(ir & r, Rect)
        assert_type(r.T, np.ndarray[tuple[Literal[2], Literal[2]], np.dtype[np.float64]])

        # 6. round / ceil / floor return types
        assert_type(p.round(), IntPoint)
        assert_type(p.round(2), Point)
        assert_type(p.ceil(), IntPoint)
        assert_type(p.floor(), IntPoint)

        assert_type(pts.round(), IntPointArray[Literal[3]])
        assert_type(pts.round(2), PointArray[Literal[3]])
        assert_type(pts.ceil(), IntPointArray[Literal[3]])
        assert_type(pts.floor(), IntPointArray[Literal[3]])

        assert_type(vm.round(), IntPointMap[Literal[2], Literal[3]])
        assert_type(vm.round(2), VectorMap[Literal[2], Literal[3]])
        assert_type(pm.round(2), PointMap[Literal[2], Literal[3]])
        assert_type(vm.ceil(), IntPointMap[Literal[2], Literal[3]])
        assert_type(vm.floor(), IntPointMap[Literal[2], Literal[3]])

        assert_type(r.round(), IntRect)
        assert_type(r.round(2), Rect)
        assert_type(r.ceil(), IntRect)
        assert_type(r.floor(), IntRect)

        # 7. concat & concatenate return types and promotion
        assert_type(pts.concat(pts, (7.0, 8.0)), PointArray[Any])
        assert_type(PointArray.concatenate([pts, Point(7.0, 8.0)]), PointArray[Any])

        assert_type(ipts.concat(ipts, IntPoint(7, 8), (9, 10)), IntPointArray[Any])
        assert_type(ipts.concat(pts), PointArray[Any])
        assert_type(IntPointArray.concatenate([ipts, (7, 8)]), IntPointArray[Any])
        assert_type(IntPointArray.concatenate([ipts, Point(7.5, 8.5)]), PointArray[Any])

        # 8. mean, sum, std, var return types and promotion
        assert_type(pts.mean(axis=0), Point)
        assert_type(pts.mean(axis=1), np.ndarray[tuple[Literal[3]], np.dtype[np.float64]])
        assert_type(pts.mean(axis=1, keepdims=True), np.ndarray[Any, np.dtype[np.float64]])
        assert_type(pts.sum(axis=0), Point)
        assert_type(pts.sum(axis=1), np.ndarray[tuple[Literal[3]], np.dtype[np.float64]])
        assert_type(pts.sum(), np.float64)
        assert_type(pts.std(axis=0), Point)
        assert_type(pts.std(axis=1), np.ndarray[tuple[Literal[3]], np.dtype[np.float64]])
        assert_type(pts.var(axis=0), Point)
        assert_type(pts.var(axis=1), np.ndarray[tuple[Literal[3]], np.dtype[np.float64]])

        assert_type(ipts.mean(axis=0), Point)
        assert_type(ipts.mean(axis=1), np.ndarray[tuple[Literal[3]], np.dtype[np.float64]])
        assert_type(ipts.sum(axis=0), IntPoint)
        assert_type(ipts.sum(axis=1), np.ndarray[tuple[Literal[3]], np.dtype[np.int64]])
        assert_type(ipts.sum(), np.int64)

        assert_type(pm.mean(axis=(0, 1)), Point)
        assert_type(pm.mean(axis=0), PointArray[Literal[3]])
        assert_type(pm.mean(axis=1), PointArray[Literal[2]])
        assert_type(pm.mean(axis=2), np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.floating[Any]]])
        assert_type(pm.sum(axis=(0, 1)), Point)
        assert_type(pm.sum(axis=0), PointArray[Any])
        assert_type(pm.sum(axis=2), np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float64]])
        assert_type(pm.std(axis=(0, 1)), Point)
        assert_type(pm.std(axis=0), PointArray[Literal[3]])
        assert_type(pm.var(axis=(0, 1)), Point)
        assert_type(pm.var(axis=0), PointArray[Literal[3]])

        assert_type(ipm.mean(axis=(0, 1)), Point)
        assert_type(ipm.mean(axis=0), PointArray[Literal[3]])
        assert_type(ipm.sum(axis=(0, 1)), IntPoint)
        assert_type(ipm.sum(axis=0), IntPointArray[Any])

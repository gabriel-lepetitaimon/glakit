from __future__ import annotations

from typing import Any, Literal, assert_type

import pytest

from glakit.typing import DefaultKey, TypedKey, TypedKeyDict


# =====================================================================
# 1. Runtime Tests: TypedKey
# =====================================================================
class TestTypedKey:
    def test_basic_validation_and_coercion(self) -> None:
        key = TypedKey("count", int)
        assert key.validate(42) == 42
        # Default strict=False allows Pydantic coercion
        assert key.validate("42") == 42

    def test_strict_mode(self) -> None:
        strict_key = TypedKey("count", int, strict=True)
        assert strict_key.validate(42) == 42

        with pytest.raises(TypeError, match="Invalid value for key 'count'"):
            strict_key.validate("42")

        # Override instance strictness per call
        assert strict_key.validate("42", strict=False) == 42

    def test_complex_types(self) -> None:
        union_key = TypedKey("opt", int | None, strict=True)
        assert union_key.validate(10) == 10
        assert union_key.validate(None) is None
        with pytest.raises(TypeError):
            union_key.validate("10")

        nested_key = TypedKey("matrix", list[dict[str, float]], strict=True)
        valid_val = [{"a": 1.5}, {"b": 2.0}]
        assert nested_key.validate(valid_val) == valid_val
        with pytest.raises(TypeError):
            nested_key.validate([{"a": "not_a_float"}])

    def test_hashable_and_immutability(self) -> None:
        k1 = TypedKey("id", int)
        k2 = TypedKey("id", int)
        assert k1 == k2
        assert hash(k1) == hash(k2)
        assert len({k1, k2}) == 1


# =====================================================================
# 2. Runtime Tests: DefaultKey
# =====================================================================
class TestDefaultKey:
    def test_static_default(self) -> None:
        key = DefaultKey("timeout", int, default=30, strict=True)
        assert key.get_default() == 30

    def test_none_as_valid_default(self) -> None:
        key = DefaultKey("nickname", str | None, default=None, strict=True)
        assert key.get_default() is None

    def test_default_factory_returns_fresh_instances(self) -> None:
        key = DefaultKey("tags", list[str], default_factory=list, strict=True)
        list1 = key.get_default()
        list2 = key.get_default()
        assert list1 == []
        assert list1 is not list2

    def test_invalid_initialization_raises(self) -> None:
        # Neither default nor default_factory
        with pytest.raises(ValueError, match="Specify exactly one"):
            DefaultKey("bad", int)

        # Both default and default_factory
        with pytest.raises(ValueError, match="Specify exactly one"):
            DefaultKey("bad", int, default=1, default_factory=lambda: 1)

        # Default value does not match expected type
        with pytest.raises(TypeError, match="Invalid value for key 'bad'"):
            DefaultKey("bad", int, default="not_an_int", strict=True)  # type: ignore[arg-type]

        # Factory returns invalid type at resolution time
        bad_factory_key = DefaultKey("bad_factory", int, default_factory=lambda: "oops", strict=True)  # type: ignore[arg-type, return-value]
        with pytest.raises(TypeError):
            bad_factory_key.get_default()


# =====================================================================
# 3. Runtime Tests: TypedKeyDict
# =====================================================================
class TestTypedKeyDict:
    def test_set_get_contains_del_and_raw_interop(self) -> None:
        age_key = TypedKey("age", int, strict=True)
        name_key = TypedKey("name", str, strict=True)

        data = TypedKeyDict[str, Any]()
        data[age_key] = 25
        data["name"] = "Alice"  # Raw key assignment

        # Storage uses unwrapped key.key
        assert dict(data) == {"age": 25, "name": "Alice"}
        assert age_key in data
        assert "age" in data
        assert data[age_key] == 25
        assert data[name_key] == "Alice"

        del data[age_key]
        assert age_key not in data
        assert "age" not in data

    def test_validation_on_set_and_corrupted_raw_read(self) -> None:
        port_key = TypedKey("port", int, strict=True)
        data = TypedKeyDict[str, Any]()

        # Reject invalid type on assignment
        with pytest.raises(TypeError):
            data[port_key] = "8080"  # type: ignore[assignment]

        # Reject corrupted data inserted via raw key upon reading with TypedKey
        data["port"] = "corrupted"
        with pytest.raises(TypeError):
            _ = data[port_key]

    def test_get_and_resolve(self) -> None:
        req_key = TypedKey("req", int, strict=True)
        opt_key = DefaultKey("opt", int, default=10, strict=True)
        data = TypedKeyDict[str, Any]()

        assert data.get(req_key) is None
        assert data.get(req_key, "fallback") == "fallback"
        assert data.get(opt_key) == 10
        assert data.resolve(opt_key) == 10

        data[opt_key] = 99
        assert data.get(opt_key) == 99
        assert data.resolve(opt_key) == 99

    def test_pop(self) -> None:
        k = TypedKey("score", int, strict=True)
        data = TypedKeyDict[str, Any]({"score": 100})

        assert data.pop(k) == 100
        assert k not in data

        # Pop missing with default
        assert data.pop(k, -1) == -1

        # Pop missing without default
        with pytest.raises(KeyError):
            data.pop(k)

        # Corrupted value is validated BEFORE deletion
        data["score"] = "invalid"
        with pytest.raises(TypeError):
            data.pop(k)
        assert "score" in data  # Key was not deleted on failure

    def test_setdefault(self) -> None:
        k = TypedKey("items", list[str], strict=True)
        data = TypedKeyDict[str, Any]()

        res1 = data.setdefault(k, ["a"])
        assert res1 == ["a"]
        assert data[k] == ["a"]

        # Existing key is returned without overwriting
        res2 = data.setdefault(k, ["b"])
        assert res2 == ["a"]


# =====================================================================
# 4. Static Type Inference Tests (Verified by Pylance / Pyright)
# =====================================================================
def test_static_type_inference() -> None:
    """Verify static type inference with typing.assert_type.

    If Pylance reports any error in this function (outside # type: ignore lines),
    type inference has regressed.
    """
    k_int = TypedKey("int_val", int)
    k_union = TypedKey("union_val", int | None)
    k_literal = TypedKey("mode", Literal["fast", "safe"])
    k_def = DefaultKey("timeout", float, default=1.5)

    # 1. Key type inference (requires PEP 747 TypeForm enabled in Pylance)
    assert_type(k_int, TypedKey[str, int])
    assert_type(k_union, TypedKey[str, int | None])
    assert_type(k_literal, TypedKey[str, Literal["fast", "safe"]])
    assert_type(k_def, DefaultKey[str, float])

    # 2. Validate return type
    assert_type(k_union.validate(123), int | None)

    # 3. TypedKeyDict lookup & mutation inference
    d = TypedKeyDict[str, Any]()
    d[k_int] = 10
    d[k_union] = None
    d[k_literal] = "fast"
    d["raw"] = "hello"

    assert_type(d[k_int], int)
    assert_type(d[k_union], int | None)
    assert_type(d[k_literal], Literal["fast", "safe"])
    assert_type(d["raw"], Any)

    # 4. get() and resolve() inference
    assert_type(d.get(k_int), int | None)
    assert_type(d.get(k_int, "missing"), int | str)
    assert_type(d.get(k_def), float)  # Guaranteed float, not float | None!
    assert_type(d.resolve(k_def), float)

    # 5. pop() and setdefault() inference
    assert_type(d.pop(k_int), int)
    assert_type(d.pop(k_int, None), int | None)
    assert_type(d.setdefault(k_int, 0), int)

    # 6. Negative static checks (must be flagged by Pylance)
    with pytest.raises(TypeError):
        d[k_int] = "wrong_type"  # type: ignore[assignment]
    with pytest.raises(TypeError):
        d[k_literal] = "invalid_literal"  # type: ignore[assignment]
    d.resolve(k_int)  # type: ignore[arg-type]

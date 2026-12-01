from __future__ import annotations

import numpy as np
import pytest

from glakit.color import HSV, RGB, RGBA


class TestRGB:
    def test_creation_and_properties(self):
        c1 = RGB((255, 0, 128))
        assert isinstance(c1, RGB)
        assert c1.shape == (3,)
        assert c1.dtype == np.uint8
        assert (c1.r, c1.g, c1.b) == (255, 0, 128)
        assert c1.tuple == (255, 0, 128)

        # Positional and keyword channel arguments
        assert RGB(255, 0, 128) == c1
        assert RGB(r=255, g=0, b=128) == c1
        assert RGB(255, g=0, b=128) == c1

        # Invalid constructor signatures
        with pytest.raises(TypeError):
            RGB(255)  # type: ignore
        with pytest.raises(TypeError):
            RGB(255, 0)  # type: ignore

        # From HEX (3 and 6 chars)
        assert RGB("#f08") == RGB((255, 0, 136))
        assert RGB("#ff0080") == RGB((255, 0, 128))

        # From CSS3 name
        red = RGB("red")
        assert red == RGB((255, 0, 0))
        assert str(red) == "red"
        assert red.to_hex() == "#ff0000"

        # From normalized floats [0.0, 1.0]
        c_float = RGB((1.0, 0.5, 0.0))
        assert c_float == RGB((255, 128, 0))
        assert RGB(1.0, 0.5, 0.0) == RGB((255, 128, 0))

    def test_immutability_and_copy(self):
        c = RGB((10, 20, 30))
        assert not c.flags.writeable
        with pytest.raises(TypeError):
            c[0] = 99  # type: ignore

        arr = c.copy()
        assert type(arr) is np.ndarray
        assert arr.flags.writeable
        arr[0] = 99
        assert c.r == 10

    def test_saturating_arithmetic(self):
        c = RGB((200, 100, 10))
        # Overflow saturates at 255
        c_add = c + 100
        assert isinstance(c_add, RGB)
        assert c_add == RGB((255, 200, 110))

        # Underflow saturates at 0
        c_sub = c - 50
        assert isinstance(c_sub, RGB)
        assert c_sub == RGB((150, 50, 0))

        # Multiplication & division
        c_mul = c * 2
        assert isinstance(c_mul, RGB)
        assert c_mul == RGB((255, 200, 20))

        # In-place operations forbidden
        with pytest.raises(TypeError):
            c += 10  # type: ignore

    def test_alpha_drop_warning_and_conversions(self):
        rgba = RGBA((10, 20, 30, 128))
        with pytest.warns(UserWarning, match="Alpha channel dropped"):
            rgb = RGB(rgba)
        assert isinstance(rgb, RGB)
        assert rgb == RGB((10, 20, 30))

        # Conversion back to RGBA
        rgba_opaque = rgb.as_rgba()
        assert isinstance(rgba_opaque, RGBA)
        assert rgba_opaque == RGBA((10, 20, 30, 255))

        rgba_half = rgb.as_rgba(alpha=0.5)
        assert rgba_half == RGBA((10, 20, 30, 128))

    def test_blend_lighten_darken(self):
        black = RGB((0, 0, 0))
        white = RGB((255, 255, 255))
        mid = black.blend(white, alpha=0.5)
        assert isinstance(mid, RGB)
        assert mid == RGB((128, 128, 128))

        # Lighten and darken
        gray = RGB((100, 150, 200))
        lighter = gray.lighten(0.2)
        assert isinstance(lighter, RGB)
        assert lighter == RGB((151, 201, 251))

        darker = gray.darken(0.2)
        assert isinstance(darker, RGB)
        assert darker == RGB((49, 99, 149))

        # Saturation bounds and identity at factor=0.0
        assert white.lighten(0.5) == white
        assert black.darken(0.5) == black
        assert gray.lighten(0.0) == gray
        assert gray.darken(0.0) == gray


class TestRGBA:
    def test_creation_and_properties(self):
        c = RGBA((10, 20, 30, 40))
        assert isinstance(c, RGBA)
        assert c.shape == (4,)
        assert (c.r, c.g, c.b, c.a) == (10, 20, 30, 40)
        assert c.tuple == (10, 20, 30, 40)
        assert c.to_hex() == "#0a141e28"

        # Positional and keyword channel arguments
        assert RGBA(10, 20, 30, 40) == c
        assert RGBA(r=10, g=20, b=30, a=40) == c
        assert RGBA(10, 20, 30) == RGBA((10, 20, 30, 255))
        assert RGBA(r=10, g=20, b=30) == RGBA((10, 20, 30, 255))

        # Invalid constructor signatures
        with pytest.raises(TypeError):
            RGBA(10)  # type: ignore
        with pytest.raises(TypeError):
            RGBA(10, 20)  # type: ignore

        # 3-channel input defaults to opaque alpha=255
        c_from_rgb = RGBA((10, 20, 30))
        assert c_from_rgb == RGBA((10, 20, 30, 255))

        # 4-char and 8-char HEX
        assert RGBA("#1234") == RGBA((0x11, 0x22, 0x33, 0x44))
        assert RGBA("#11223380") == RGBA((0x11, 0x22, 0x33, 0x80))

    def test_equality_and_hashing(self):
        c1 = RGBA((255, 0, 0, 255))
        c2 = RGBA("red")
        assert c1 == c2
        assert len({c1, c2}) == 1

    def test_lighten_and_darken(self):
        c = RGBA((100, 100, 100, 128))
        assert c.lighten(0.2) == RGBA((151, 151, 151, 179))
        assert c.darken(0.2) == RGBA((49, 49, 49, 77))


class TestHSV:
    def test_creation_and_properties(self):
        c = HSV((120.0, 0.5, 0.75))
        assert isinstance(c, HSV)
        assert c.shape == (3,)
        assert c.dtype == np.float64
        assert (c.h, c.s, c.v) == (120.0, 0.5, 0.75)
        assert c.tuple == (120.0, 0.5, 0.75)

        # Positional and keyword channel arguments
        assert HSV(120.0, 0.5, 0.75) == c
        assert HSV(h=120.0, s=0.5, v=0.75) == c
        assert HSV(120.0, s=0.5, v=0.75) == c

        # Invalid constructor signatures
        with pytest.raises(TypeError):
            HSV(120.0)  # type: ignore
        with pytest.raises(TypeError):
            HSV(120.0, 0.5)  # type: ignore

        # Strict modulo wrapping on H in [0.0, 360.0)
        c_wrap = HSV((480.0, 0.5, 0.75))
        assert c_wrap == HSV((120.0, 0.5, 0.75))

        c_neg_wrap = HSV((-60.0, 1.0, 1.0))
        assert c_neg_wrap == HSV((300.0, 1.0, 1.0))

        c_360 = HSV((360.0, 1.0, 1.0))
        assert c_360.h == 0.0
        assert c_360 == HSV((0.0, 1.0, 1.0))

    def test_immutability_and_copy(self):
        c = HSV((240.0, 1.0, 1.0))
        assert not c.flags.writeable
        with pytest.raises(TypeError):
            c[0] = 180.0  # type: ignore

        arr = c.copy()
        assert type(arr) is np.ndarray
        assert arr.flags.writeable
        arr[0] = 180.0
        assert c.h == 240.0

    def test_conversions(self):
        red_hsv = HSV("red")
        assert red_hsv == HSV((0.0, 1.0, 1.0))
        assert red_hsv.as_rgb() == RGB((255, 0, 0))
        assert red_hsv.as_rgba(alpha=0.5) == RGBA((255, 0, 0, 128))
        assert red_hsv.to_hex() == "#ff0000"
        assert red_hsv.to_name() == "red"

        lime_hsv = HSV((120.0, 1.0, 1.0))
        assert lime_hsv.as_rgb() == RGB((0, 255, 0))
        assert RGB.as_color(lime_hsv) == RGB((0, 255, 0))
        assert RGBA.as_color(lime_hsv) == RGBA((0, 255, 0, 255))

        # Invalid shape or type
        with pytest.raises(ValueError):
            HSV((120.0, 0.5))  # type: ignore
        with pytest.raises(ValueError):
            HSV((120.0, 0.5, 0.5, 1.0))  # type: ignore

    def test_arithmetic_operations(self):
        c = HSV((350.0, 0.5, 0.5))

        # Addition: H wraps modulo 360.0, S and V clamp to 1.0
        c_add = c + (30.0, 0.8, 0.2)
        assert isinstance(c_add, HSV)
        assert c_add == HSV((20.0, 1.0, 0.7))

        # Subtraction: H wraps modulo 360.0, S and V clamp to 0.0
        c_sub = HSV((10.0, 0.5, 0.5)) - (30.0, 0.8, 0.2)
        assert isinstance(c_sub, HSV)
        assert c_sub == HSV((340.0, 0.0, 0.3))

        # Binary operations between two HSV instances
        c1 = HSV((350.0, 0.5, 0.5))
        c2 = HSV((20.0, 0.2, 0.1))
        assert (c1 + c2) == HSV((10.0, 0.7, 0.6))
        assert (c2 - c1) == HSV((30.0, 0.0, 0.0))

        # Scalar multiplication and division
        c_mul = HSV((200.0, 0.4, 0.3)) * 2.0
        assert isinstance(c_mul, HSV)
        assert c_mul == HSV((40.0, 0.8, 0.6))

        c_div = HSV((180.0, 0.8, 0.6)) / 2.0
        assert isinstance(c_div, HSV)
        assert c_div == HSV((90.0, 0.4, 0.3))

        # Unary operators (+c, -c)
        c_pos = +HSV((120.0, 0.5, 0.8))
        assert isinstance(c_pos, HSV)
        assert c_pos == HSV((120.0, 0.5, 0.8))

        c_neg = -HSV((120.0, 0.5, 0.8))
        assert isinstance(c_neg, HSV)
        assert c_neg == HSV((240.0, 0.0, 0.0))

        # In-place operations forbidden
        with pytest.raises(TypeError):
            c += 10.0  # type: ignore

    def test_jitter(self):
        base = HSV((200, 0.7, 0.5))
        rng = np.random.default_rng(42)
        samples = [base.jitter(hue=0.1, saturation=0.1, value=0.1, rng=rng) for _ in range(5)]
        assert all(isinstance(s, HSV) for s in samples)
        assert len({s.tuple for s in samples}) > 1

        # Zero jitter returns identical HSV
        zero_gen = base.jitter(hue=0.0, saturation=0.0, value=0.0)
        assert zero_gen == base


class TestColorPydanticIntegration:
    def test_pydantic_validation_serialization_and_schema(self):
        pydantic = pytest.importorskip("pydantic")

        class StyleConfig(pydantic.BaseModel):
            model_config = pydantic.ConfigDict(validate_assignment=True)
            stroke: RGB
            fill: RGBA
            fill_no_alpha: RGBA
            accent: HSV

        cfg = StyleConfig(
            stroke="#ff0000",
            fill=(0, 255, 0, 125),
            fill_no_alpha=(0, 255, 0),
            accent=(240.0, 1.0, 1.0),
        )
        assert isinstance(cfg.stroke, RGB) and cfg.stroke == RGB((255, 0, 0))
        assert isinstance(cfg.fill, RGBA) and cfg.fill == RGBA((0, 255, 0, 125))
        assert isinstance(cfg.fill_no_alpha, RGBA) and cfg.fill_no_alpha == RGBA((0, 255, 0, 255))
        assert isinstance(cfg.accent, HSV) and cfg.accent == HSV((240.0, 1.0, 1.0))

        # Python dump yields HEX strings (omitting ff alpha)
        dumped = cfg.model_dump(mode="python")
        assert dumped["stroke"] == "#ff0000"
        assert dumped["fill"] == "#00ff007d"
        assert dumped["fill_no_alpha"] == "#00ff00"
        assert dumped["accent"] == "#0000ff"

        # JSON round-trip
        reloaded = StyleConfig.model_validate_json(cfg.model_dump_json())
        assert reloaded.stroke == cfg.stroke
        assert reloaded.fill == cfg.fill
        assert reloaded.fill_no_alpha == cfg.fill_no_alpha
        assert reloaded.accent == cfg.accent

        # Validation error on invalid color
        with pytest.raises(pydantic.ValidationError):
            StyleConfig(stroke="not_a_color", fill=(0, 0, 0, 255), fill_no_alpha=(0, 0, 0), accent=(0.0, 0.0, 0.0))  # type: ignore

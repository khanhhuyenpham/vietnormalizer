"""Regression and invariant tests for numeric-only normalization."""

import unicodedata

import pytest

from vietnormalizer import VietnameseNormalizer
from vietnormalizer.numeric_processor import is_lexical_character


@pytest.fixture
def normalizer():
    return VietnameseNormalizer(enable_transliteration=False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hôm nay tôi nhận được 105 đơn hàng.", "Hôm nay tôi nhận được một trăm lẻ năm đơn hàng."),
        ("Tôi có 5 đồng nghiệp.", "Tôi có năm đồng nghiệp."),
        ("Nhà có 3 đồng hồ.", "Nhà có ba đồng hồ."),
        ("Tôi đi trên 2 đường khác nhau.", "Tôi đi trên hai đường khác nhau."),
        ("Đây là một người đẹp.", "Đây là một người đẹp."),
    ],
)
def test_unicode_word_boundary_regressions(normalizer, text, expected):
    output = normalizer.normalize_numeric(text)
    assert output == expected
    assert "đồngơn" not in output


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("Giá là 105đ.", "một trăm lẻ năm đồng"),
        ("Giá là 105 đ.", "một trăm lẻ năm đồng"),
        ("Giá là 105₫.", "một trăm lẻ năm đồng"),
        ("Giá là 105 ₫.", "một trăm lẻ năm đồng"),
        ("Giá là 105 đồng.", "một trăm lẻ năm đồng"),
        ("Gói nặng 2kg.", "hai ki-lô-gam"),
        ("Gói nặng 2 kg.", "hai ki-lô-gam"),
        ("Tăng 12%.", "mười hai phần trăm"),
    ],
)
def test_marker_positives(normalizer, text, fragment):
    assert fragment in normalizer.normalize_numeric(text)


@pytest.mark.parametrize("suffix", ["ơn", "ường", "ẹp", "e\u0301"])
@pytest.mark.parametrize("marker", ["đ", "m", "g", "l", "s", "h", "t"])
def test_short_marker_followed_by_unicode_word_is_not_consumed(normalizer, marker, suffix):
    text = f"Có 5 {marker}{suffix}."
    output = normalizer.normalize_numeric(text)
    assert marker + unicodedata.normalize("NFC", suffix) in unicodedata.normalize("NFC", output)


@pytest.mark.parametrize(
    ("text", "expected_fragment"),
    [
        ("Gói hàng nặng 2.5 kg.", "hai phẩy năm ki-lô-gam"),
        ("Gói hàng nặng 2,5 kg.", "hai phẩy năm ki-lô-gam"),
        ("Giá sản phẩm là 150.000 đồng.", "một trăm năm mươi nghìn đồng"),
        ("Doanh thu tăng 12,5%.", "mười hai phẩy năm phần trăm"),
        ("Tỷ lệ lỗi nằm trong khoảng 3-5%.", "ba đến năm phần trăm"),
        ("Nhà máy có 1.015 linh kiện.", "một nghìn không trăm mười lăm"),
        ("Tiền đặt cọc là 2.000 HKD.", "hai nghìn đô la Hồng Kông"),
        ("Phiên bản hiện tại là 2.5.", "hai chấm năm"),
        ("Số điện thoại là 0912345678.", "không chín một hai ba bốn năm sáu bảy tám"),
    ],
)
def test_numeric_classification(normalizer, text, expected_fragment):
    assert expected_fragment in normalizer.normalize_numeric(text)


def test_bare_version_and_ip_are_kept(normalizer):
    assert normalizer.normalize_numeric("Mã 2.5 và IP 192.168.1.1.") == "Mã 2.5 và IP 192.168.1.1."


def test_numeric_only_preserves_non_numeric_text(normalizer):
    text = "OpenAI & Cà phê — nguyên trạng."
    assert normalizer.normalize_numeric(text) == text


def test_idempotent(normalizer):
    once = normalizer.normalize_numeric("Gói 2.5 kg giá 105đ.")
    assert normalizer.normalize_numeric(once) == once


def test_lexical_character_includes_letters_and_combining_marks():
    assert is_lexical_character("đ")
    assert is_lexical_character("\u0301")
    assert not is_lexical_character(" ")


def test_non_string_is_rejected_atomically(normalizer):
    with pytest.raises(TypeError, match="Unicode string"):
        normalizer.normalize_numeric(123)

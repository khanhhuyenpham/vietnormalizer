"""Numeric-only Vietnamese text normalization.

This module deliberately leaves non-numeric text untouched.  It reuses the
upstream number verbalizer, but applies numeric transforms without the lexical
replacement, transliteration, lower-casing, or general text-cleaning stages.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from .processor import VietnameseTextProcessor


Replacement = str | Callable[[re.Match[str]], str]


def is_lexical_character(character: str) -> bool:
    """Return whether *character* can be part of a Unicode lexical word."""
    return bool(character) and unicodedata.category(character)[0] in {"L", "M"}


class NumericTextProcessor(VietnameseTextProcessor):
    """Normalize numeric expressions while preserving all unrelated text."""

    _NUMBER = r"[+-]?\d+(?:(?:[.,]\d+)+)?"
    _VERSION_CUE = re.compile(
        r"(?P<cue>\b(?:phiên\s+bản|version)(?:\s+\w+){0,4}?\s+(?:là\s+)?v?)"
        r"(?P<value>\d+(?:\.\d+)+)",
        re.IGNORECASE,
    )
    _IP_ADDRESS = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
    _BARE_VERSION = re.compile(r"(?<![\w.])v?\d+(?:\.\d+){1,3}(?![\w.])", re.IGNORECASE)
    _PHONE = re.compile(
        r"(?<!\d)(?:\+84[\s.-]?|0)(?:\d[\s.-]?){8,10}\d(?!\d)"
    )
    _CURRENCY = re.compile(
        rf"(?P<amount>{_NUMBER})\s*(?P<marker>đồng|VND|VNĐ|USD|HKD|₫|đ|\$)",
        re.IGNORECASE,
    )
    _CURRENCY_PREFIX = re.compile(
        rf"(?P<marker>\$)\s*(?P<amount>{_NUMBER})",
        re.IGNORECASE,
    )
    _PERCENT = re.compile(rf"(?P<amount>{_NUMBER})\s*%")
    _PERCENT_RANGE = re.compile(
        r"(?P<start>[+-]?\d+(?:[.,]\d+)?)\s*[-–—]\s*"
        r"(?P<end>[+-]?\d+(?:[.,]\d+)?)\s*%"
    )
    _MEASUREMENT_NUMBER = re.compile(_NUMBER)
    _GROUPED_INTEGER = re.compile(r"[+-]?\d{1,3}(?:[.,]\d{3})+")
    _DECIMAL = re.compile(r"(?P<sign>[+-]?)(?P<integer>\d+)[.,](?P<fraction>\d+)")

    def __init__(self) -> None:
        super().__init__()
        self._numeric_unit_patterns: list[tuple[str, re.Pattern[str]]] = []
        for unit in sorted(self.UNIT_MAP, key=len, reverse=True):
            pattern = re.compile(
                rf"(?P<amount>{self._NUMBER})\s*(?P<unit>{re.escape(unit)})",
                re.IGNORECASE,
            )
            self._numeric_unit_patterns.append((unit, pattern))

    @staticmethod
    def _has_safe_lexical_boundaries(text: str, start: int, end: int) -> bool:
        return not (
            (start and is_lexical_character(text[start - 1]))
            or (end < len(text) and is_lexical_character(text[end]))
        )

    def _safe_sub(self, pattern: re.Pattern[str], replacement: Replacement, text: str) -> str:
        """Apply a replacement only at Unicode lexical boundaries."""

        def replace(match: re.Match[str]) -> str:
            if not self._has_safe_lexical_boundaries(text, match.start(), match.end()):
                return match.group(0)
            try:
                return replacement(match) if callable(replacement) else replacement
            except (ArithmeticError, TypeError, ValueError):
                # A failed parse is atomic: preserve the complete raw span.
                return match.group(0)

        return pattern.sub(replace, text)

    def _digits_to_words(self, value: str) -> str:
        return " ".join(self.DIGITS[digit] for digit in value if digit.isdigit())

    def _numeric_value_to_words(self, value: str) -> str:
        raw_value = value
        sign = ""
        if value.startswith("-"):
            sign, value = "âm ", value[1:]
        elif value.startswith("+"):
            sign, value = "dương ", value[1:]

        if self._GROUPED_INTEGER.fullmatch(raw_value):
            return sign + self.number_to_words(value.replace(".", "").replace(",", ""))

        decimal = self._DECIMAL.fullmatch(value)
        if decimal:
            integer = self.number_to_words(decimal.group("integer"))
            fraction = self._digits_to_words(decimal.group("fraction"))
            return f"{sign}{integer} phẩy {fraction}"

        return sign + self.number_to_words(value)

    def _version_to_words(self, value: str) -> str:
        return " chấm ".join(self._digits_to_words(part) for part in value.split("."))

    def _protect(
        self,
        text: str,
        patterns: tuple[re.Pattern[str], ...],
        *,
        offset: int = 0,
    ) -> tuple[str, dict[str, str]]:
        protected: dict[str, str] = {}

        def replace(match: re.Match[str]) -> str:
            key = chr(0xE000 + offset + len(protected))
            protected[key] = match.group(0)
            return key

        for pattern in patterns:
            text = pattern.sub(replace, text)
        return text, protected

    @staticmethod
    def _restore(text: str, protected: dict[str, str]) -> str:
        for key, value in protected.items():
            text = text.replace(key, value)
        return text

    def convert_numeric_currency(self, text: str) -> str:
        marker_words = {
            "đ": "đồng",
            "₫": "đồng",
            "đồng": "đồng",
            "vnd": "đồng",
            "vnđ": "đồng",
            "$": "đô la",
            "usd": "đô la",
            "hkd": "đô la Hồng Kông",
        }

        def replace(match: re.Match[str]) -> str:
            amount = self._numeric_value_to_words(match.group("amount"))
            return f"{amount} {marker_words[match.group('marker').lower()]}"

        text = self._safe_sub(self._CURRENCY, replace, text)
        return self._safe_sub(
            self._CURRENCY_PREFIX,
            lambda match: (
                f"{self._numeric_value_to_words(match.group('amount'))} "
                f"{marker_words[match.group('marker').lower()]}"
            ),
            text,
        )

    def convert_numeric_measurements(self, text: str) -> str:
        for unit, pattern in self._numeric_unit_patterns:
            text = self._safe_sub(
                pattern,
                lambda match, unit=unit: (
                    f"{self._numeric_value_to_words(match.group('amount'))} "
                    f"{self.UNIT_MAP[unit]}"
                ),
                text,
            )
        return text

    def convert_numeric_phones(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            raw = match.group(0)
            prefix = "cộng " if raw.startswith("+") else ""
            return prefix + self._digits_to_words(raw)

        return self._safe_sub(self._PHONE, replace, text)

    def process_numeric_text(self, text: str) -> str:
        """Normalize only numeric expressions; preserve everything else."""
        if not text:
            return ""

        text = unicodedata.normalize("NFC", text)

        # Contextual classification happens before general verbalization.
        text = self._VERSION_CUE.sub(
            lambda match: match.group("cue") + self._version_to_words(match.group("value")),
            text,
        )

        # Unambiguous typed spans take precedence over visually similar bare
        # versions (for example ``2.5 kg`` and ``150.000 đồng``).
        text = self.convert_numeric_currency(text)
        text = self._safe_sub(
            self._PERCENT_RANGE,
            lambda match: (
                f"{self._numeric_value_to_words(match.group('start'))} đến "
                f"{self._numeric_value_to_words(match.group('end'))} phần trăm"
            ),
            text,
        )
        text = self._safe_sub(
            self._PERCENT,
            lambda match: self._numeric_value_to_words(match.group("amount")) + " phần trăm",
            text,
        )
        text = self.convert_numeric_phones(text)
        text = self.convert_numeric_measurements(text)

        # Protect IP addresses before treating a dot followed by exactly three
        # digits as a thousands separator.
        text, protected = self._protect(text, (self._IP_ADDRESS,))
        text = self._safe_sub(
            self._GROUPED_INTEGER,
            lambda match: self._numeric_value_to_words(match.group(0)),
            text,
        )

        # Remaining bare semantic versions are ambiguous identifiers. Keep them
        # unless an explicit version cue classified them above.
        text, protected_versions = self._protect(
            text, (self._BARE_VERSION,), offset=len(protected)
        )
        protected.update(protected_versions)

        text = self.convert_address_number(text)
        text = self.convert_year_range(text)
        text = self.convert_date(text)
        text = text.replace("ngày ngày ", "ngày ")
        text = self.convert_time(text)
        text = self.convert_ordinal(text)
        text = self.convert_decimal(text)
        text = self.convert_roman_numerals(text)
        text = self.convert_standalone_numbers(text)
        return self._restore(text, protected)

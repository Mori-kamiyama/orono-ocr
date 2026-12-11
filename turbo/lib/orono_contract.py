"""Shared v0 line contract. Order models may only permute immutable OCR text."""

from dataclasses import dataclass

@dataclass(frozen=True)
class Detection:
    line_id: str
    quad: tuple  # top-left, top-right, bottom-right, bottom-left in original pixels
    score: float
    direction: str

"""Các bộ định vị vùng chứa biển báo (Localizers)."""

from src.localizers.full_image import FullImageLocalizer
from src.localizers.hsv_contour import HSVContourLocalizer

__all__ = ["FullImageLocalizer", "HSVContourLocalizer"]

"""Decode one document into display-oriented RGB pages."""

from collections.abc import Iterator
from math import ceil
from pathlib import Path

from PIL import Image, ImageOps

MAX_PAGE_PIXELS = 40_000_000


def _check_size(width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise ValueError("input page has no pixels")
    if width * height > MAX_PAGE_PIXELS:
        raise ValueError(f"input page exceeds {MAX_PAGE_PIXELS:,} pixels")


def _display_image(image: Image.Image) -> Image.Image:
    _check_size(*image.size)
    image = ImageOps.exif_transpose(image)
    has_alpha = image.mode in ("RGBA", "RGBa", "LA", "La", "PA")
    palette_mode = getattr(image.palette, "mode", "")
    if has_alpha or "transparency" in image.info or (image.mode == "P" and palette_mode.endswith("A")):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def read_pages(source: Path | Image.Image, pdf_dpi: int) -> Iterator[Image.Image]:
    if isinstance(source, Image.Image):
        yield _display_image(source)
        return
    if source.suffix.lower() != ".pdf":
        with Image.open(source) as image:
            yield _display_image(image)
        return

    try:
        import pymupdf
    except ModuleNotFoundError as exc:
        if exc.name != "pymupdf":
            raise
        raise RuntimeError("PDF input requires PyMuPDF (install the orono-ocr[pdf] extra)") from exc

    with pymupdf.open(source) as document:
        if document.needs_pass:
            raise ValueError("PDF input is password-protected")
        if not document.page_count:
            raise ValueError("PDF input has no pages")
        for page in document:
            scale = pdf_dpi / 72
            _check_size(ceil(page.rect.width * scale), ceil(page.rect.height * scale))
            raster = page.get_pixmap(dpi=pdf_dpi, colorspace=pymupdf.csRGB, alpha=False)
            yield Image.frombytes("RGB", (raster.width, raster.height), raster.samples)

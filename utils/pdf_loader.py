"""Utilities for loading text from PDF documents."""

from __future__ import annotations

from typing import BinaryIO

from pypdf import PdfReader


def extract_text_from_pdf(file_obj: BinaryIO) -> str:
    """Read each page from a PDF file-like object and return combined text."""
    reader = PdfReader(file_obj)
    extracted_pages = []

    for page in reader.pages:
        page_text = page.extract_text() or ""
        extracted_pages.append(page_text.strip())

    return "\n\n".join(page for page in extracted_pages if page)

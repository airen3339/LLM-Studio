"""Document loader - Parse Word, PDF, TXT, Markdown, CSV, Excel, HTML files."""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


@dataclass
class Document:
    """A parsed document chunk."""
    content: str
    metadata: dict

    def __repr__(self):
        src = self.metadata.get("source", "unknown")
        return f"Document(source={src}, len={len(self.content)})"


class DocumentLoader:
    """Load and parse various document formats into text chunks."""

    SUPPORTED_EXTENSIONS = {
        ".txt", ".md", ".csv", ".json", ".jsonl",
        ".pdf", ".docx", ".doc",
        ".xlsx", ".xls",
        ".html", ".htm",
        ".pptx",
        ".epub",
    }

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_file(self, file_path: str) -> list[Document]:
        """Load a single file and return list of Document chunks."""
        p = Path(file_path)
        ext = p.suffix.lower()

        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        text = self._extract_text(p, ext)
        if not text.strip():
            return []

        chunks = self._split_text(text)
        return [
            Document(
                content=chunk,
                metadata={"source": str(p), "filename": p.name, "ext": ext},
            )
            for chunk in chunks
        ]

    def load_directory(self, dir_path: str, recursive: bool = True) -> list[Document]:
        """Load all supported files from a directory."""
        p = Path(dir_path)
        if not p.is_dir():
            raise ValueError(f"Not a directory: {dir_path}")

        docs = []
        pattern = "**/*" if recursive else "*"
        for fp in p.glob(pattern):
            if fp.is_file() and fp.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    docs.extend(self.load_file(str(fp)))
                except Exception as e:
                    print(f"Warning: Failed to load {fp}: {e}")
        return docs

    def _extract_text(self, path: Path, ext: str) -> str:
        """Extract raw text from a file based on its extension."""
        if ext in (".txt", ".md"):
            return self._load_text(path)
        elif ext == ".pdf":
            return self._load_pdf(path)
        elif ext in (".docx", ".doc"):
            return self._load_docx(path)
        elif ext in (".xlsx", ".xls"):
            return self._load_excel(path)
        elif ext == ".csv":
            return self._load_csv(path)
        elif ext in (".html", ".htm"):
            return self._load_html(path)
        elif ext == ".pptx":
            return self._load_pptx(path)
        elif ext == ".epub":
            return self._load_epub(path)
        elif ext in (".json", ".jsonl"):
            return self._load_text(path)
        else:
            return self._load_text(path)

    @staticmethod
    def _load_text(path: Path) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    @staticmethod
    def _load_pdf(path: Path) -> str:
        try:
            import pymupdf  # PyMuPDF
            doc = pymupdf.open(str(path))
            texts = []
            for page in doc:
                texts.append(page.get_text())
            doc.close()
            return "\n\n".join(texts)
        except ImportError:
            pass

        try:
            from pdfminer.high_level import extract_text
            return extract_text(str(path))
        except ImportError:
            raise ImportError(
                "PDF parsing requires 'pymupdf' or 'pdfminer.six'. "
                "Install: pip install pymupdf  or  pip install pdfminer.six"
            )

    @staticmethod
    def _load_docx(path: Path) -> str:
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            # Also extract from tables
            for table in doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        paragraphs.append(" | ".join(cells))
            return "\n\n".join(paragraphs)
        except ImportError:
            raise ImportError(
                "DOCX parsing requires 'python-docx'. Install: pip install python-docx"
            )

    @staticmethod
    def _load_excel(path: Path) -> str:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
            texts = []
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                texts.append(f"[Sheet: {sheet_name}]")
                for row in ws.iter_rows(values_only=True):
                    cells = [str(c) if c is not None else "" for c in row]
                    if any(cells):
                        texts.append(" | ".join(cells))
            wb.close()
            return "\n".join(texts)
        except ImportError:
            raise ImportError(
                "Excel parsing requires 'openpyxl'. Install: pip install openpyxl"
            )

    @staticmethod
    def _load_csv(path: Path) -> str:
        import csv
        rows = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                rows.append(" | ".join(row))
        return "\n".join(rows)

    @staticmethod
    def _load_html(path: Path) -> str:
        try:
            from bs4 import BeautifulSoup
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")
            # Remove script and style elements
            for element in soup(["script", "style"]):
                element.decompose()
            return soup.get_text(separator="\n", strip=True)
        except ImportError:
            # Fallback: basic tag stripping
            import re
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                html = f.read()
            text = re.sub(r"<[^>]+>", " ", html)
            return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _load_pptx(path: Path) -> str:
        try:
            from pptx import Presentation
            prs = Presentation(str(path))
            texts = []
            for i, slide in enumerate(prs.slides, 1):
                slide_texts = [f"[Slide {i}]"]
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        for para in shape.text_frame.paragraphs:
                            text = para.text.strip()
                            if text:
                                slide_texts.append(text)
                texts.append("\n".join(slide_texts))
            return "\n\n".join(texts)
        except ImportError:
            raise ImportError(
                "PPTX parsing requires 'python-pptx'. Install: pip install python-pptx"
            )

    @staticmethod
    def _load_epub(path: Path) -> str:
        try:
            import ebooklib
            from ebooklib import epub
            from bs4 import BeautifulSoup

            book = epub.read_epub(str(path))
            texts = []
            for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
                soup = BeautifulSoup(item.get_content(), "html.parser")
                text = soup.get_text(separator="\n", strip=True)
                if text:
                    texts.append(text)
            return "\n\n".join(texts)
        except ImportError:
            raise ImportError(
                "EPUB parsing requires 'ebooklib' and 'beautifulsoup4'. "
                "Install: pip install ebooklib beautifulsoup4"
            )

    def _split_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks."""
        # Try to split on paragraphs first, then sentences, then by size
        separators = ["\n\n", "\n", "¡£", ".", "£¡", "£¿", "! ", "? ", "; ", "£»"]

        chunks = []
        self._recursive_split(text, separators, 0, chunks)
        return chunks

    def _recursive_split(
        self, text: str, separators: list[str], sep_idx: int, result: list[str]
    ):
        if len(text) <= self.chunk_size:
            if text.strip():
                result.append(text.strip())
            return

        if sep_idx >= len(separators):
            # Force split by chunk_size
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunk = text[i : i + self.chunk_size].strip()
                if chunk:
                    result.append(chunk)
            return

        sep = separators[sep_idx]
        parts = text.split(sep)

        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) > self.chunk_size and current:
                result.append(current.strip())
                # Overlap: keep tail of current
                overlap_text = current[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
                current = overlap_text + part
            else:
                current = candidate

        if current.strip():
            if len(current) > self.chunk_size:
                self._recursive_split(current, separators, sep_idx + 1, result)
            else:
                result.append(current.strip())


def get_supported_extensions() -> list[str]:
    """Return list of supported file extensions."""
    return sorted(DocumentLoader.SUPPORTED_EXTENSIONS)

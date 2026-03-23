import re

import fitz
from Objects import Document


def parse_pdf(pdf_path: str, id: str, title: str, description: str, labels: list[str] = []) -> Document:
    id = re.sub(r"[^A-Za-z0-9_-]", "_", str(id).replace(" ", "_"))
    pages_content = []

    with fitz.open(pdf_path) as pdf:
        for page in pdf:
            page_text = page.get_text("text").rstrip() + "\n"
            pages_content.append(page_text)

    complete_text = "".join(pages_content)

    document = Document(
        id=id,
        title=title,
        extension=".pdf",
        complete_content=complete_text.strip(),
        pages_content=pages_content,
        description=description,
        labels=labels,
    )

    return document


def sanitize_filename(text):
    text = re.sub(r'[\\/*?:"<>|]', "_", text)
    text = re.sub(r"\s+", "_", text.strip())
    return text[:50]

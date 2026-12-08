
from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path: str):

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text() or ""

        documents.append({
            "content": text,
            "source": file_path,
            "page": page_number + 1
        })

    return documents


def load_txt(file_path: str):

    path = Path(file_path)

    text = path.read_text(encoding="utf-8")

    return [{
        "content": text,
        "source": str(path),
        "page": None
    }]


def load_document(file_path: str):

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

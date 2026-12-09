
import re
from pathlib import Path

from pypdf import PdfReader
from docx import Document as WordDocument
from docx.text.paragraph import Paragraph
from docx.table import Table

from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """基础文本清洗"""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    # 合并连续的多个空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def parse_pdf(file_path: Path):
    """解析 PDF，每一页单独保留页码"""

    reader = PdfReader(str(file_path))
    documents = []

    for page_num, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""
        text = clean_text(text)

        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "file_type": "pdf",
                    "page": page_num
                }
            )
        )

    return documents


def parse_docx(file_path: Path):
    """解析 Word，保留段落和表格的先后顺序"""

    word = WordDocument(str(file_path))
    parts = []

    for block in word.iter_inner_content():

        if isinstance(block, Paragraph):

            text = block.text.strip()

            if text:
                parts.append(text)

        elif isinstance(block, Table):

            rows = []

            for row in block.rows:

                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                rows.append(" | ".join(cells))

            parts.append("\n".join(rows))

    text = clean_text("\n\n".join(parts))

    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "file_type": "docx"
            }
        )
    ]


def parse_text(file_path: Path):
    """解析 Markdown 和 TXT"""

    text = file_path.read_text(encoding="utf-8-sig")
    text = clean_text(text)

    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "file_type": file_path.suffix.lstrip(".")
            }
        )
    ]


def parse_file(file_path: str):

    path = Path(file_path)
    suffix = path.suffix.lower()

    if not path.exists():
        raise FileNotFoundError(path)

    if suffix == ".pdf":
        return parse_pdf(path)

    elif suffix == ".docx":
        return parse_docx(path)

    elif suffix in [".md", ".txt"]:
        return parse_text(path)

    else:
        raise ValueError(
            f"暂不支持的文件格式：{suffix}"
        )


if __name__ == "__main__":

    file_path = Path(__file__).resolve().parent.parent / "data" / "kubernetes详细教程.md"

    documents = parse_file(str(file_path))

    print("解析完成！")
    print("提取页面/文档数量：", len(documents))

    for doc in documents[:3]:

        print("\n========== 文档内容 ==========")
        print(doc.page_content[:500])

        print("\n========== Metadata ==========")
        print(doc.metadata)

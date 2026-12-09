
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_parser import parse_file


def chunk_documents(documents):

    # 创建文本切分器
    splitter = RecursiveCharacterTextSplitter(

        # 每个 Chunk 的目标长度
        chunk_size=500,

        # 相邻 Chunk 的重叠长度
        chunk_overlap=80,

        # 优先按照合理的文本边界切分
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            "、",
            " ",
            ""
        ],

        # 记录每个 Chunk 在原文中的字符起始位置
        add_start_index=True
    )

    # 将 Document 拆分为多个 Document
    chunks = splitter.split_documents(documents)

    # 添加 Chunk 编号
    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_index"] = index

    return chunks


if __name__ == "__main__":

    file_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "kubernetes详细教程.md"
    )

    # 第一步：文档解析
    documents = parse_file(str(file_path))

    print("原始文档数量：", len(documents))

    # 第二步：文本切分
    chunks = chunk_documents(documents)

    print("切分后的 Chunk 数量：", len(chunks))

    # 第三步：查看结果
    for chunk in chunks[:3]:

        print("\n==============================")

        print("Chunk ID：", chunk.metadata["chunk_index"])

        print("字符长度：", len(chunk.page_content))

        print("Metadata：", chunk.metadata)

        print("文本内容：")
        print(chunk.page_content)

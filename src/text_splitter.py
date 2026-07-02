from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text):
    """
    Splits text into smaller chunks for embedding.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    chunks = splitter.split_text(text)

    return chunks 
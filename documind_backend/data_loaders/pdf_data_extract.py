
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdf_data(pdf_path):
    """
    Load and extract text from a PDF document.

    Args:
        pdf_path (str): Path of the PDF file to be loaded.

    Returns:
        list: List of extracted LangChain Document objects,
              including their source filename in metadata.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        RuntimeError: If PDF loading or text extraction fails.
    """

    try:
        # Convert the provided path into a Path object.
        pdf_path = Path(pdf_path)

        # Check whether the PDF file exists.
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"PDF file not found: {pdf_path}"
            )

        # Initialize the PDF loader.
        loader = PyPDFLoader(str(pdf_path))

        # Load PDF pages lazily to avoid loading everything at once initially.
        documents = loader.lazy_load()

        # Store the extracted PDF pages.
        pdf_documents = []

        # Extract each page and attach its source filename.
        for doc in documents:
            doc.metadata["source"] = pdf_path.name
            pdf_documents.append(doc)

        # Return all extracted PDF documents.
        return pdf_documents

    except FileNotFoundError:
        raise

    except Exception as e:
        raise RuntimeError(
            f"Failed to load PDF document: {str(e)}"
        ) from e

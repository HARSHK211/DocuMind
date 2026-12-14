from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

def load_pdf_data(pdf_path):
    loader=PyPDFLoader(pdf_path)

    documents=loader.lazy_load()
    pdf_documents = []

    for doc in documents:
        doc.metadata["source"] = Path(pdf_path).name

        pdf_documents.append(doc)
    return pdf_documents




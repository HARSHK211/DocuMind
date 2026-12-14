import requests

from bs4 import BeautifulSoup
from langchain_core.documents import Document


def load_url_data(url):

    response = requests.get(
        url,
        timeout=20
    )

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    # Remove unwanted HTML
    for tag in soup([
        "script",
        "style",
        "nav",
        "footer",
        "header"
    ]):
        tag.decompose()

    # Extract main content
    main = soup.find("main")

    if main:

        text = main.get_text(
            " ",
            strip=True
        )

    else:

        text = soup.get_text(
            " ",
            strip=True
        )

    # Create LangChain Document
    document = Document(
        page_content=text,
        metadata={
            "source": url,
            "source_type": "url"
        }
    )


    # VERY IMPORTANT
    # Return ONLY a list of Documents
    return [document]
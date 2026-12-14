
import requests

from bs4 import BeautifulSoup
from langchain_core.documents import Document


def load_url_data(url):
    """
    Load and extract meaningful text content from a website URL.

    Args:
        url (str): Website URL provided by the user.

    Returns:
        list: A list containing a LangChain Document object
              with extracted webpage content and source metadata.

    Raises:
        ValueError: If the URL is empty or invalid.
        RuntimeError: If the webpage cannot be fetched or processed.
    """

    try:
        # Validate the URL before sending an HTTP request.
        if not url or not isinstance(url, str):
            raise ValueError("Please provide a valid website URL.")

        if not url.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")

        # Send an HTTP GET request to retrieve the webpage.
        response = requests.get(
            url,
            timeout=20,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; DocuMind/1.0)"
            }
        )

        # Raise an exception if the server returns an HTTP error.
        response.raise_for_status()

        # Parse the HTML content of the webpage.
        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Remove HTML elements that do not contain useful main content.
        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header"
        ]):
            tag.decompose()

        # Try to locate the main content section of the webpage.
        main = soup.find("main")

        if main:
            # Extract text from the main section if available.
            text = main.get_text(" ", strip=True)
        else:
            # Otherwise, extract text from the entire webpage.
            text = soup.get_text(" ", strip=True)

        # Check whether meaningful text was extracted.
        if not text.strip():
            raise ValueError("No readable content found on this webpage.")

        # Create a LangChain Document with extracted text and metadata.
        document = Document(
            page_content=text,
            metadata={
                "source": url,
                "source_type": "url"
            }
        )

        # Return a list containing the Document object.
        return [document]

    except ValueError:
        raise

    except requests.exceptions.Timeout as e:
        raise RuntimeError(
            "The website took too long to respond. Please try again."
        ) from e

    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Failed to fetch webpage: {str(e)}"
        ) from e

    except Exception as e:
        raise RuntimeError(
            f"Failed to process webpage content: {str(e)}"
        ) from e

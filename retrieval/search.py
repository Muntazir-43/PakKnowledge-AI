
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
import threading

import chromadb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "pakknowledge_documents"
_COLLECTION_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_chroma_collection():
    """Initialize and cache the persistent ChromaDB collection."""
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"ChromaDB directory not found: {CHROMA_DIR}"
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    return client.get_collection(
        name=COLLECTION_NAME,
    )


def get_chroma_collection():
    """Return the cached ChromaDB collection in a thread-safe manner."""
    with _COLLECTION_LOCK:
        return _load_chroma_collection()


def normalize_text(text: str) -> str:
    """Normalize text for duplicate detection."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def is_low_value_page(text: str) -> bool:
    """
    Identify obvious navigation-only, cover, contact-only, or boilerplate passages.

    This is intentionally conservative so factual passages that happen to
    include a URL, address, or phone number are preserved.
    """
    normalized = normalize_text(text)

    if not normalized:
        return True

    words = normalized.split()

    # Avoid indexing/searching extremely short fragments.
    if len(words) < 15:
        return True

    lower_text = text.lower()

    # Filter short cover/title/map-label fragments (e.g. "Map of Punjab", book covers).
    if len(words) < 30:
        has_contact_token = bool(
            re.search(r"(?:www\.|https?://|@|\+?\d[\d\s()-]{6,})", lower_text)
        )
        is_map_or_cover = (
            normalized.startswith("map of ")
            or "an initiative of the government" in normalized
            or "as modified upto" in normalized
        )
        # Check if text is mostly uppercase/title-case with no sentence punctuation.
        has_sentence_period = "." in re.sub(r"www\.[^\s]+", "", lower_text)
        if has_contact_token or is_map_or_cover or not has_sentence_period:
            return True

    # Filter contact-only blocks (addresses, phone numbers, URLs with minimal prose).
    contact_hits = len(
        re.findall(
            r"(?:www\.[^\s]+|https?://[^\s]+|\S+@\S+|\(?\+?\d{2,4}\)?[\s.-]?\d{2,4}[\s.-]?\d{4,})",
            lower_text,
        )
    )
    if contact_hits >= 2 and len(words) < 45:
        return True

    # Filter impressum / photo-credit / publication-disclaimer boilerplate.
    if (
        ("impressum" in normalized and "photo credits" in normalized)
        or (
            "this guide contains information from sources" in normalized
            and "it is not guaranteed" in normalized
            and len(words) < 200
        )
    ):
        return True

    markers = [
        "table of contents",
        "list of figures",
        "list of tables",
        "acknowledgements",
        "acknowledgments",
        "all rights reserved",
        "all copyrights are reserved",
        "copyright",
        "bibliography",
        "references",
    ]

    marker_hits = sum(
        1 for marker in markers if marker in normalized
    )

    # Filter only pages strongly dominated by navigation/reference text.
    if marker_hits >= 2 and len(words) < 180:
        return True

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) >= 5:
        dot_leaders = sum(
            1 for line in lines
            if re.search(r"\.{5,}|_{5,}", line)
        )

        if dot_leaders / len(lines) >= 0.45:
            return True

    return False


def is_duplicate(candidate: dict, selected: list[dict]) -> bool:
    """Detect exact and highly overlapping passages."""

    candidate_text = normalize_text(candidate.get("text", ""))

    if not candidate_text:
        return True

    candidate_tokens = set(candidate_text.split())

    for existing in selected:

        existing_text = normalize_text(
            existing.get("text", "")
        )

        if candidate_text == existing_text:
            return True

        existing_tokens = set(existing_text.split())

        smaller_size = min(
            len(candidate_tokens),
            len(existing_tokens)
        )

        if smaller_size >= 20:

            overlap = (
                len(candidate_tokens & existing_tokens)
                / smaller_size
            )

            if overlap >= 0.90:
                return True

    return False


def search_documents(
    query: str,
    top_k: int = 5,
    candidate_multiplier: int = 4,
    max_per_page: int = 1,
) -> list[dict]:
    """
    Retrieve relevant passages from ChromaDB.

    Improvements:
    - Retrieve additional candidates.
    - Include category metadata.
    - Remove duplicate passages.
    - Improve page diversity.
    - Filter obvious navigation-only passages.

    Lower cosine distance indicates a closer match.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if candidate_multiplier < 1:
        raise ValueError(
            "candidate_multiplier must be at least 1."
        )

    if max_per_page < 1:
        raise ValueError(
            "max_per_page must be at least 1."
        )

    collection = get_chroma_collection()

    total = collection.count()

    if total == 0:
        return []

    # Retrieve more candidates than the final requested number.
    candidate_count = min(
        max(top_k * candidate_multiplier, top_k),
        total
    )

    results = collection.query(
        query_texts=[query.strip()],
        n_results=candidate_count,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    candidates = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index, text in enumerate(documents):

        if not text or not text.strip():
            continue

        metadata = metadatas[index] or {}
        distance = distances[index]

        if is_low_value_page(text):
            continue

        candidates.append({
            "text": text.strip(),

            "source": metadata.get(
                "source",
                "Unknown source"
            ),

            "title": metadata.get(
                "title",
                "Untitled document"
            ),

            "category": metadata.get(
                "category",
                "Uncategorized"
            ),

            "source_type": metadata.get(
                "source_type"
            ),

            "page": metadata.get("page"),

            "chunk_index": metadata.get(
                "chunk_index"
            ),

            "distance": (
                float(distance)
                if distance is not None
                else None
            ),
        })

    # ChromaDB already orders results by cosine distance.
    # Preserve this relevance ordering while applying diversity.
    selected = []
    page_counts = defaultdict(int)

    # First pass: limit repeated passages from the same page.
    for candidate in candidates:

        page_key = (
            candidate["source"],
            (
                candidate["page"]
                if candidate["page"] is not None
                else candidate["chunk_index"]
            ),
        )

        if page_counts[page_key] >= max_per_page:
            continue

        if is_duplicate(candidate, selected):
            continue

        selected.append(candidate)
        page_counts[page_key] += 1

        if len(selected) >= top_k:
            break

    # Second pass: fill remaining slots if necessary.
    # This avoids returning too few results for small collections.
    if len(selected) < top_k:

        for candidate in candidates:

            if candidate in selected:
                continue

            if is_duplicate(candidate, selected):
                continue

            selected.append(candidate)

            if len(selected) >= top_k:
                break

    return selected


if __name__ == "__main__":

    question = input(
        "Enter a question about Pakistan: "
    ).strip()

    results = search_documents(
        question,
        top_k=8
    )

    for number, passage in enumerate(
        results,
        start=1
    ):

        print(f"\n--- Result {number} ---")

        print(
            f"Source: {passage['title']}"
        )

        print(
            f"Category: {passage['category']}"
        )

        if passage["page"] is not None:
            print(
                f"Page: {passage['page']}"
            )

        if passage["distance"] is not None:
            print(
                f"Distance: {passage['distance']:.4f}"
            )

        print(
            passage["text"][:700]
        )

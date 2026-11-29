"""Interface every database backend implements. Retrievers only talk to this."""
from typing import Protocol


class VectorStore(Protocol):
    def add(self, collection: str, docs: list[dict]) -> None:
        """Upsert docs by _id. Searchable docs carry an 'embedding' field."""

    def search(self, collection: str, vector: list[float], k: int, where: dict | None = None) -> list[dict]:
        """Top k docs most similar to vector, best first. Each result has a 'score' field."""

    def find(self, collection: str, **match) -> list[dict]:
        """Plain lookup by equality, e.g. find("dialogs", input_id="lotr-1", role="example")."""

"""Interface every retriever follows: build a query, retrieve, format for the prompt."""


class Retriever:
    def __init__(self, store, k=2):
        self.store = store  # any db.base.VectorStore
        self.k = k

    def build_query(self, **inputs):
        """Turn the stage inputs into the text to embed."""
        raise NotImplementedError

    def retrieve(self, query, k):
        """Return up to k raw results, most similar first."""
        raise NotImplementedError

    def format(self, results):
        """Turn the results into the text block that goes in the prompt."""
        raise NotImplementedError

    def __call__(self, **inputs):
        return self.format(self.retrieve(self.build_query(**inputs), self.k))

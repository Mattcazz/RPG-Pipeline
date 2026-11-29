"""Few-shot examples for the dialog stage: similar past dialogs, ready to paste in the prompt."""
import json

from llm import embed
from retrievers.base import Retriever


class DialogExamples(Retriever):
    @staticmethod
    def serialize(inp):
        """Turn a dialog input (world, characters, conflict) into the text that gets embedded.

        Must be the same when storing an input (seed.py) and when searching with a new one,
        otherwise the similarity scores mean nothing.
        """
        world = inp["world"]
        conflict = inp["conflict"]

        characters = "; ".join(
            f"{c['personality']} (voice: {c['voice']['tone']})" for c in inp["characters"]
        )
        relationships = " ".join(r["description"] for r in conflict.get("relationships", []))

        return (
            f"genre: {world['genre']}. tone: {world['tone']}. "
            f"conflict genre: {', '.join(conflict.get('conflict_genre', []))}. "
            f"characters: {characters}. "
            f"conflict: {conflict['conflict']} "
            f"relationships: {relationships}"
        )

    def build_query(self, world, characters, conflict):
        """The arguments are the raw JSON strings produced by the previous stages."""
        return self.serialize({
            "world": json.loads(world),
            "characters": json.loads(characters)["characters"],
            "conflict": json.loads(conflict),
        })

    def retrieve(self, query, k):
        """Inputs most similar to the query, each with its example dialog (inputs without one are skipped)."""
        hits = self.store.search("inputs", embed([query])[0], k, where={"split": "index"})
        results = []
        for hit in hits:
            dialogs = self.store.find("dialogs", input_id=hit["_id"], role="example")
            if dialogs:
                results.append({"similarity": hit["score"], "input": hit["input"], "dialogue": dialogs[0]["dialogue"]})
        return results

    def format(self, results):
        return "\n\n".join(
            f"Example {n}:\n" + json.dumps({"dialogue": r["dialogue"]}, ensure_ascii=False, indent=2)
            for n, r in enumerate(results, 1)
        )

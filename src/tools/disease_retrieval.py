import os
import pickle
import re
from functools import lru_cache

from tools.embedding import embed_texts
from tools.lemedisco import load_disease_mapping
from tools.tool import Tool

EMBEDDINGS_FILE = "data/embeddings/diseases_sapbert.pkl"

# Below this SapBERT similarity, a match isn't reliable enough to show as a
# candidate - report no match instead of a misleading low-confidence guess.
MIN_SIMILARITY = 0.5


def normalize_text(text):
    text = text.lower().strip()
    return " ".join(text.split())


class DiseaseRetriever:

    def __init__(self, diseases):
        self.diseases = diseases

        self.entries = list(diseases.values())
        self.names = [
            re.sub(r"^\d+(?:\.\d+)*\s+", "", disease["name"])
            for disease in self.entries
        ]

        self.embeddings = self._load_or_create_embeddings()

    def _embed(self, texts):
        return embed_texts(texts)

    def _load_or_create_embeddings(self):

        if os.path.exists(EMBEDDINGS_FILE):

            with open(EMBEDDINGS_FILE, "rb") as f:
                cached = pickle.load(f)

            if cached["names"] == self.names:
                print("Loaded cached SapBERT disease embeddings.")
                return cached["embeddings"]

            print("Disease list changed. Rebuilding embeddings...")

        print("Creating SapBERT disease embeddings...")

        embeddings = self._embed(self.names)

        os.makedirs(
            os.path.dirname(EMBEDDINGS_FILE),
            exist_ok=True
        )

        with open(EMBEDDINGS_FILE, "wb") as f:
            pickle.dump(
                {
                    "names": self.names,
                    "embeddings": embeddings
                },
                f
            )

        print(
            f"Saved SapBERT embeddings to "
            f"{EMBEDDINGS_FILE}"
        )

        return embeddings

    def search(self, query, top_k=5):

        # --------------------------------
        # Semantic retrieval with SapBERT
        # --------------------------------

        query_embedding = self._embed([query])[0]

        semantic_scores = self.embeddings @ query_embedding

        # --------------------------------
        # Rank by SapBERT similarity
        # --------------------------------

        results = []

        for index, disease in enumerate(self.entries):

            name = disease["name"]

            semantic_score = float(
                semantic_scores[index]
            )

            results.append(
                {
                    "name": name,
                    "index": disease["index"],
                    "similarity": semantic_score
                }
            )

        results.sort(
            key=lambda x: x["similarity"],
            reverse=True
        )

        unique_results = []
        seen = set()

        for result in results:
            name = result["name"].strip().lower()

            if name in seen:
                continue

            seen.add(name)
            unique_results.append(result)

        above_cutoff = [
            result for result in unique_results
            if result["similarity"] >= MIN_SIMILARITY
        ]

        return above_cutoff[:top_k]

@lru_cache(maxsize=1)
def _get_retriever():
    return DiseaseRetriever(load_disease_mapping())


def disease_retrieval_tool(query, top_k=5):
    return _get_retriever().search(query, top_k=top_k)


def _build_calls(ctx):
    disease = ctx.entities.get("disease")
    return [{"query": disease, "top_k": 5}] if disease else []


def _format(results):
    return [
        f"{i}. {item['name']} (similarity={item['similarity']:.4f})"
        for i, item in enumerate(results, 1)
    ]


TOOLS = [
    Tool(
        name="disease_retrieval",
        icon="🔍",
        title="Disease lookup",
        description=(
            "Resolve a disease name to biomedical disease concepts. Select only when "
            "the user just wants to look up or identify a disease. Tools that need a "
            "disease resolve it automatically."
        ),
        function=disease_retrieval_tool,
        parameters={
            "query": {"type": "string", "description": "Disease name to search for."},
            "top_k": {"type": "integer", "minimum": 1}
        },
        build_calls=_build_calls,
        confirm_key="disease",
        format_result=_format,
        empty_message="No matching diseases found."
    )
]

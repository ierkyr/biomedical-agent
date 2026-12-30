import os
import pickle
import re
from functools import lru_cache

from tools.embedding import embed_texts
from tools.phenocauz import load_phenocauz_data
from tools.tool import Tool


EMBEDDINGS_FILE = "data/embeddings/symptoms_sapbert.pkl"

# Below this SapBERT similarity, a match isn't reliable enough to show as a
# candidate - report no match instead of a misleading low-confidence guess.
MIN_SIMILARITY = 0.5


def normalize_text(text):
    text = text.lower().strip()
    return " ".join(text.split())


def normalize_phenotype_name(text):
    text = str(text).strip()
    text = re.sub(r"^\d+(?:\.\d+)*\s+", "", text)
    return text


class SymptomRetriever:

    def __init__(self, phenocauz_df):

        self.df = phenocauz_df

        self.names = [
            normalize_phenotype_name(name)
            for name in self.df["phenotype"].astype(str).tolist()
        ]

        self.embeddings = self._load_or_create_embeddings()

    def _embed(self, texts):
        return embed_texts(texts)

    def _load_or_create_embeddings(self):

        if os.path.exists(EMBEDDINGS_FILE):

            with open(EMBEDDINGS_FILE, "rb") as f:
                cached = pickle.load(f)

            if cached["names"] == self.names:

                print(
                    "Loaded cached SapBERT symptom embeddings."
                )

                return cached["embeddings"]

            print(
                "Phenocauz symptom list changed. "
                "Rebuilding embeddings..."
            )

        print(
            "Creating SapBERT symptom embeddings..."
        )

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
            f"Saved SapBERT symptom embeddings to "
            f"{EMBEDDINGS_FILE}"
        )

        return embeddings

    def search(self, query, top_k=5):

        query_normalized = normalize_text(query)

        # A literal (case/whitespace-insensitive) name match is pinned to 1.0,
        # but other close candidates are still returned alongside it — same
        # behavior as disease_retrieval, so the user always has alternatives
        # to choose from instead of a single forced pick.
        query_embedding = self._embed([query])[0]

        semantic_scores = (
            self.embeddings @ query_embedding
        )

        results = []

        for index, row in self.df.iterrows():

            is_exact = normalize_text(self.names[index]) == query_normalized

            results.append(
                {
                    "name": row["phenotype"],
                    "phenotype_id": row["phenotype_id"],
                    "similarity": 1.0 if is_exact else float(
                        semantic_scores[index]
                    )
                }
            )

        results.sort(
            key=lambda x: x["similarity"],
            reverse=True
        )

        above_cutoff = [
            result for result in results
            if result["similarity"] >= MIN_SIMILARITY
        ]

        return above_cutoff[:top_k]


@lru_cache(maxsize=1)
def _get_retriever():
    return SymptomRetriever(load_phenocauz_data())


def symptom_retrieval_tool(query, top_k=5):
    return _get_retriever().search(query, top_k=top_k)


def _build_calls(ctx):
    symptoms = list(dict.fromkeys(ctx.entities.get("symptoms", [])))
    return [{"query": symptom, "top_k": 5} for symptom in symptoms]


def _format(results):
    return [
        f"{i}. {item['name']} (similarity={item['similarity']:.4f})"
        for i, item in enumerate(results, 1)
    ]


TOOLS = [
    Tool(
        name="symptom_retrieval",
        icon="🔍",
        title="Phenotype lookup",
        description=(
            "Resolve a symptom description to Phenocauz phenotype concepts. Select only "
            "when the user just wants to look up a phenotype. Tools that need symptoms "
            "resolve them automatically."
        ),
        function=symptom_retrieval_tool,
        parameters={
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1}
        },
        build_calls=_build_calls,
        confirm_key="symptoms",
        format_result=_format,
        empty_message="No matching phenotypes found."
    )
]

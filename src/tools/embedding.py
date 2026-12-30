from functools import lru_cache

import torch
from transformers import AutoTokenizer, AutoModel

MODEL_PATH = "models/sapbert"


@lru_cache(maxsize=1)
def load_sapbert():
    """Load the SapBERT tokenizer and model once per process."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_PATH, local_files_only=True)
    model.eval()
    return tokenizer, model


def embed_texts(texts):
    """Return L2-normalized SapBERT [CLS] embeddings for a list of strings."""
    tokenizer, model = load_sapbert()

    with torch.no_grad():
        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=25,
            return_tensors="pt"
        )

        outputs = model(**tokens)
        embeddings = outputs.last_hidden_state[:, 0, :]
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()

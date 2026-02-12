"""Vector-based intent router using local embeddings for fast classification."""

import json
import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

INTENTS_PATH = Path(__file__).parent / "intents.json"

# Model tiers mapping
TIER_MODELS = {
    1: "gpt-4o-mini",
    2: "claude-sonnet-4-5",
    3: "llama-3.3-70b-instruct",
}

TIER_LABELS = {
    1: "GPT-4o-mini (Fast)",
    2: "Claude Sonnet 4.5 (Strong)",
    3: "Llama-3.3-70B (Backup)",
}


_TIER_SUFFIXES = {1: "Fast", 2: "Strong", 3: "Backup"}


def update_tier_labels(registry: dict):
    """Update TIER_LABELS with official model names from the live registry."""
    for tier, slug in TIER_MODELS.items():
        if slug in registry:
            name = registry[slug].get("name", slug)
            TIER_LABELS[tier] = f"{name} ({_TIER_SUFFIXES.get(tier, '')})"


class RoutingResult:
    """Result of an intent classification."""

    def __init__(self, intent: str, confidence: float, tier: int, learned: bool = False):
        self.intent = intent
        self.confidence = confidence
        self.tier = tier
        self.model_id = TIER_MODELS[tier]
        self.model_label = TIER_LABELS[tier]
        self.learned = learned


class VectorRouter:
    """Local vector-based intent router with active learning support."""

    CONFIDENCE_THRESHOLD = 0.6

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.model: SentenceTransformer | None = None
        self.intents_data: dict = {}
        self.embeddings: np.ndarray | None = None
        self.labels: list[dict] = []  # [{intent, tier, example_index}]

    def load(self, status_callback=None):
        """Load the embedding model and build the vector index."""
        if status_callback:
            status_callback("Loading embedding model...")
        self.model = SentenceTransformer(self.model_name)

        if status_callback:
            status_callback("Building vector index from intents...")
        self._load_intents()
        self._build_index()

    def _load_intents(self):
        """Load intents from JSON file."""
        with open(INTENTS_PATH) as f:
            self.intents_data = json.load(f)

    def _build_index(self):
        """Build the vector index from all intent examples."""
        all_examples = []
        self.labels = []

        for intent in self.intents_data["intents"]:
            for i, example in enumerate(intent["examples"]):
                all_examples.append(example)
                self.labels.append({
                    "intent": intent["name"],
                    "tier": intent["tier"],
                    "example_index": i,
                })

        if all_examples:
            self.embeddings = self.model.encode(all_examples, normalize_embeddings=True)
        else:
            self.embeddings = np.array([])

    def classify(self, query: str) -> RoutingResult:
        """Classify a query by finding the closest intent via cosine similarity."""
        query_embedding = self.model.encode([query], normalize_embeddings=True)

        # Cosine similarity (embeddings are already normalized)
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()

        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])
        best_label = self.labels[best_idx]

        return RoutingResult(
            intent=best_label["intent"],
            confidence=best_score,
            tier=best_label["tier"],
        )

    def add_learned_intent(self, query: str, intent_name: str, tier: int):
        """Add a new example to an existing intent (active learning)."""
        # Find or create the intent category
        target = None
        for intent in self.intents_data["intents"]:
            if intent["name"] == intent_name:
                target = intent
                break

        if target is None:
            target = {"name": intent_name, "tier": tier, "examples": []}
            self.intents_data["intents"].append(target)

        target["examples"].append(query)

        # Persist to disk
        with open(INTENTS_PATH, "w") as f:
            json.dump(self.intents_data, f, indent=2)

        # Rebuild index with new example
        self._build_index()

    @property
    def is_confident(self):
        """Helper to check confidence after classification (used externally)."""
        return True  # Placeholder; actual check done in app.py

    def intent_names(self) -> list[str]:
        """Return all known intent names."""
        return [i["name"] for i in self.intents_data["intents"]]

import os
from types import SimpleNamespace

from ai_research_assistant.embeddings.api_embedding import APIEmbedding


class FakeEmbeddings:
    """Stands in for client.embeddings: records each request, and answers in
    reverse order to prove results are matched to inputs by index."""

    def __init__(self):
        self.calls = []

    def create(self, model, input, dimensions, extra_body):
        self.calls.append({"size": len(input), "input_type": extra_body["input_type"]})
        data = [SimpleNamespace(index=i, embedding=[float(len(text)), 1.0]) for i, text in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))


def make_embedder(batch_size: int = 32):
    os.environ["TEST_EMBEDDING_KEY"] = "not-a-real-key"
    embedder = APIEmbedding(
        model="test-model",
        base_url="http://localhost:9",
        api_key_env_var="TEST_EMBEDDING_KEY",
        dimension=2,
        batch_size=batch_size,
    )
    fake = FakeEmbeddings()
    embedder.client = SimpleNamespace(embeddings=fake)
    return embedder, fake


def test_documents_are_sent_in_batches():
    embedder, fake = make_embedder(batch_size=32)

    vectors = embedder.embed_documents([f"chunk {i}" for i in range(70)])

    assert [call["size"] for call in fake.calls] == [32, 32, 6]
    assert all(call["input_type"] == "passage" for call in fake.calls)
    assert len(vectors) == 70


def test_results_stay_in_input_order():
    embedder, _ = make_embedder()

    vectors = embedder.embed_documents(["a", "bb", "ccc"])

    # The fake embeds each text as [length, 1], so a longer text has a larger first value.
    assert vectors[0][0] < vectors[1][0] < vectors[2][0]


def test_empty_input_makes_no_request():
    embedder, fake = make_embedder()

    assert embedder.embed_documents([]) == []
    assert fake.calls == []


def test_a_query_is_embedded_as_a_query():
    embedder, fake = make_embedder()

    embedder.embed_query("What optimizer was used?")

    assert fake.calls == [{"size": 1, "input_type": "query"}]


def test_batch_size_must_be_positive():
    os.environ["TEST_EMBEDDING_KEY"] = "not-a-real-key"
    try:
        APIEmbedding(model="m", base_url="http://localhost:9", api_key_env_var="TEST_EMBEDDING_KEY", dimension=2, batch_size=0)
    except ValueError:
        return
    raise AssertionError("batch_size=0 should be rejected")

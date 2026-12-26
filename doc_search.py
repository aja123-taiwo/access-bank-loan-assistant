from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DualDocumentIndex:
    def __init__(self, docs: list[dict[str, str]]) -> None:
        """docs: [{'doc_id': 'loans_csv', 'chunk_id': 'c1', 'text': '...'}, ...]"""
        self.docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in docs])

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        top_idx = scores.argsort()[::-1][:top_k]
        return [
            {**self.docs[i], "score": float(scores[i])}
            for i in top_idx
            if scores[i] > 0
        ]


def verify_citations_support(answer_claims: list[str], retrieved_chunks: list[dict]) -> list[dict]:
    corpus_text = " ".join(c["text"].lower() for c in retrieved_chunks)
    checks = []
    for claim in answer_claims:
        tokens = {t.strip(".,:;()").lower() for t in claim.split() if len(t) > 4}
        overlap = sum(1 for t in tokens if t in corpus_text)
        supported = bool(retrieved_chunks) and overlap >= max(1, len(tokens) // 3)
        checks.append({"claim": claim, "supported": supported, "token_overlap": overlap})
    return checks

if __name__ == "__main__":
    sample_docs = [
        {
            "doc_id": "loans_csv",
            "chunk_id": "c1",
            "text": "High risk applicants often have low credit scores and high debt ratios.",
        },
        {
            "doc_id": "policy_md",
            "chunk_id": "c2",
            "text": "Loan approval requires income verification and employment history checks.",
        },
    ]

    index = DualDocumentIndex(sample_docs)
    results = index.search("credit score debt ratio", top_k=2)
    print("Search results:", results)

    claims = [
        "Low credit scores are linked to high risk.",
        "Applicants must pass a background check.",
    ]
    checks = verify_citations_support(claims, results)
    print("Citation checks:", checks)
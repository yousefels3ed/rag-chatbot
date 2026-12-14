#!/usr/bin/env python3
"""Simple RAG chatbot — Phase 4 starter (free tools only, no API keys).

How RAG works here, in 4 steps:
  1. Load documents from ./documents and split them into chunks.
  2. Turn every chunk into an embedding (here: TF-IDF vectors with numpy).
  3. Store the vectors in memory — this is our tiny "vector database".
  4. For a question: embed it the same way, find the closest chunks
     with cosine similarity, and show them as the answer.

This version answers by showing the retrieved chunks (extractive).
The next step in Phase 4 is to pass those chunks to a real LLM
(for example with a free Gemini API key) so it writes a full answer.
"""
import html as html_lib
import math
import os
import re
import sys
from collections import Counter

import numpy as np

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documents")


def tokenize(text):
    """Split text into words (works for Arabic and English)."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def load_chunks():
    """Read every .txt file in ./documents, one paragraph = one chunk."""
    chunks = []
    for name in sorted(os.listdir(DOCS_DIR)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(DOCS_DIR, name), encoding="utf-8") as f:
            text = f.read()
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        # Merge very short paragraphs (like a title line) into the next one,
        # so a heading alone never becomes its own chunk.
        merged = []
        for p in paras:
            if merged and len(merged[-1].split()) < 15:
                merged[-1] = merged[-1] + " " + p
            else:
                merged.append(p)
        for para in merged:
            chunks.append({"source": name, "text": para})
    return chunks


class TfIdfStore:
    """A minimal vector store: TF-IDF embeddings + cosine search."""

    def __init__(self, chunks):
        self.chunks = chunks
        docs_tokens = [tokenize(ch["text"]) for ch in chunks]

        # Vocabulary: every unique word gets an index.
        self.vocab = {}
        for toks in docs_tokens:
            for t in set(toks):
                if t not in self.vocab:
                    self.vocab[t] = len(self.vocab)

        # IDF: rare words count more than common words.
        n = len(chunks)
        df = Counter()
        for toks in docs_tokens:
            for t in set(toks):
                df[t] += 1
        self.idf = np.array(
            [math.log((n + 1) / (df[t] + 1)) + 1.0 for t in self.vocab],
            dtype=float,
        )

        # Build the TF-IDF matrix, one row per chunk, L2-normalized.
        mat = np.zeros((n, len(self.vocab)))
        for i, toks in enumerate(docs_tokens):
            counts = Counter(toks)
            for t, c in counts.items():
                mat[i, self.vocab[t]] = (c / len(toks)) * self.idf[self.vocab[t]]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self.matrix = mat / np.where(norms == 0, 1, norms)

    def search(self, query, top_k=2):
        """Return the top_k chunks closest to the query."""
        toks = tokenize(query)
        counts = Counter(t for t in toks if t in self.vocab)
        if not counts:
            return []
        q = np.zeros(len(self.vocab))
        for t, c in counts.items():
            q[self.vocab[t]] = (c / len(toks)) * self.idf[self.vocab[t]]
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        q = q / norm
        scores = self.matrix @ q
        order = np.argsort(-scores)[:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in order if scores[i] > 0.05]


def answer(store, question):
    results = store.search(question)
    if not results:
        print("مش لاقي إجابة في المستندات. جرّب تسأل عن RAG أو Embeddings أو الـ Agent.")
        return
    for score, chunk in results:
        print(f"\n--- من ملف {chunk['source']} (تشابه {score:.2f}) ---")
        print(chunk["text"])


def save_html_answer(store, question, out_path=None):
    """Write the answer to an HTML page (Arabic renders correctly there,
    unlike in the Windows terminal). Returns the output path."""
    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "answer.html")
    results = store.search(question)
    if results:
        body = "".join(
            f"<h3>من ملف {html_lib.escape(chunk['source'])} (تشابه {score:.2f})</h3>"
            f"<p>{html_lib.escape(chunk['text'])}</p>"
            for score, chunk in results
        )
    else:
        body = "<p>مش لاقي إجابة في المستندات. جرّب تسأل عن RAG أو Embeddings أو الـ Agent.</p>"
    page = (
        "<!DOCTYPE html><html lang=\"ar\" dir=\"rtl\"><head><meta charset=\"utf-8\">"
        "<title>إجابة RAG</title>"
        "<style>body{font-family:sans-serif;max-width:700px;margin:40px auto;"
        "line-height:1.8;padding:0 16px}</style></head><body>"
        f"<h2>سؤالك: {html_lib.escape(question)}</h2>{body}</body></html>"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    return out_path


def main():
    chunks = load_chunks()
    store = TfIdfStore(chunks)
    print(f"RAG chatbot جاهز. عندي {len(chunks)} مقطع من {len(os.listdir(DOCS_DIR))} ملفات.")
    print("اسأل عن RAG أو Embeddings أو Vector Database أو LLM أو Agent. اكتب 'خروج' للخروج.")

    # HTML mode (fixes garbled Arabic in the Windows terminal):
    #   python rag_chatbot.py --html "ما هو RAG؟"
    # then open answer.html in the browser.
    if len(sys.argv) > 2 and sys.argv[1] == "--html":
        path = save_html_answer(store, " ".join(sys.argv[2:]))
        print(f"الإجابة اتحفظت في: {path} — افتحها في المتصفح.")
        return

    # One-shot mode: python rag_chatbot.py "ما هو RAG؟"
    if len(sys.argv) > 1:
        answer(store, " ".join(sys.argv[1:]))
        return

    while True:
        try:
            question = input("\nسؤالك: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nمع السلامة!")
            break
        if not question or question in ("خروج", "exit", "quit"):
            print("مع السلامة!")
            break
        answer(store, question)


if __name__ == "__main__":
    main()

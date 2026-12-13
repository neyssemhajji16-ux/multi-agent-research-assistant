import uuid
import chromadb
import fitz  # PyMuPDF


def pdf_pages(data: bytes):
    with fitz.open(stream=data, filetype="pdf") as doc:
        return [(i + 1, page.get_text()) for i, page in enumerate(doc)]


class Store:
    """Index vectoriel en mémoire (embeddings all-MiniLM-L6-v2 de ChromaDB)."""

    def __init__(self):
        self.col = chromadb.EphemeralClient().create_collection(f"p_{uuid.uuid4().hex}")

    def add(self, pid, pages, size=1000, step=850):
        docs, metas = [], []
        for page, text in pages:
            for start in range(0, len(text), step):
                chunk = text[start:start + size].strip()
                if len(chunk) > 80:
                    docs.append(chunk)
                    metas.append({"pid": pid, "page": page})
        if docs:
            self.col.add(ids=[uuid.uuid4().hex for _ in docs], documents=docs, metadatas=metas)

    def search(self, query, k=4, pid=None):
        res = self.col.query(query_texts=[query], n_results=k,
                             where={"pid": pid} if pid else None)
        return [(m["pid"], m["page"], d)
                for d, m in zip(res["documents"][0], res["metadatas"][0])]

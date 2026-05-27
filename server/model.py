#!/usr/bin/env python3
import hashlib
import logging

from chromadb import PersistentClient
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from transformers import T5ForConditionalGeneration, T5Tokenizer

log = logging.getLogger(__name__)


class ChromaStore:
    """Manages the ChromaDB collection, embedding model, and generation model."""

    def __init__(self, data_dir, collection_name):
        self.collection_name = collection_name
        self.data_dir = data_dir

        log.info("[1/3] Connecting to ChromaDB...")
        self.client = PersistentClient(
            path=data_dir,
            settings=Settings(allow_reset=True, anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)
        log.info(f"      ChromaDB ready — collection '{collection_name}' at {data_dir}")

        log.info("[2/3] Loading embedding model (all-MiniLM-L6-v2)...")
        log.info("      Downloading ~90MB on first run...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        log.info("      Embedding model ready")

        log.info("[3/3] Loading generation model (flan-t5-base)...")
        log.info("      Downloading ~990MB on first run — this is the slowest step...")
        _model_name = "google/flan-t5-base"
        self.tokenizer = T5Tokenizer.from_pretrained(_model_name)
        self.generator = T5ForConditionalGeneration.from_pretrained(_model_name)
        log.info("      Generation model ready")

    # -------------------------------------------------------------------------
    # Documents
    # -------------------------------------------------------------------------

    def add_documents(self, contents):
        """Embed and store new documents, skipping duplicates."""
        doc_ids = []
        new_contents = []
        skipped = 0

        for content in contents:
            doc_id = self._generate_id(content)
            existing = self.collection.get(ids=[doc_id])
            if not existing or len(existing["documents"]) == 0:
                doc_ids.append(doc_id)
                new_contents.append(content)
            else:
                skipped += 1

        added = 0
        if new_contents:
            embeddings = self.embedder.encode(new_contents)
            self.collection.add(ids=doc_ids, documents=new_contents, embeddings=embeddings)
            added = len(new_contents)

        return {"added": added, "skipped": skipped}

    def get_all_documents(self):
        knowledge = self.collection.get()
        return [
            {"id": id_, "content": content}
            for id_, content in zip(knowledge["ids"], knowledge["documents"])
        ]

    def get_document(self, doc_id):
        results = self.collection.get(ids=[doc_id])
        if not results or len(results["documents"]) == 0:
            return None
        return {"id": doc_id, "content": results["documents"][0]}

    def count(self):
        return self.collection.count()

    # -------------------------------------------------------------------------
    # RAG query
    # -------------------------------------------------------------------------

    def rag_query(self, query, n_results=3):
        """Embed query → retrieve top-k documents → generate grounded answer."""
        query_embedding = self.embedder.encode(query)
        results = self.collection.query(query_embeddings=[query_embedding], n_results=n_results)
        documents = results["documents"][0] if results["documents"] else []

        context = " ".join(documents) if documents else ""
        input_text = (
            f"Answer the following question based on the context.\n\n"
            f"Context: {context}\n\n"
            f"Question: {query}"
        )
        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
        outputs = self.generator.generate(**inputs, max_new_tokens=200)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return {"query": query, "context": context, "answer": answer}

    # -------------------------------------------------------------------------

    def _generate_id(self, content):
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

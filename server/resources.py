#!/usr/bin/env python3
import logging

import falcon

log = logging.getLogger(__name__)


class HealthResource:

    def __init__(self, store):
        self.store = store

    async def on_get(self, req, resp):
        try:
            resp.media = {
                "status": "healthy",
                "database": "connected",
                "documents": self.store.count(),
            }
        except Exception as e:
            log.exception("Health check failed")
            resp.media = {"status": "unhealthy", "error": str(e)}
            resp.status = falcon.HTTP_503


class SetupResource:

    def __init__(self, store):
        self.store = store

    async def on_get(self, req, resp):
        """GET /setup — collection status"""
        try:
            resp.media = {
                "status": "ready",
                "collection": self.store.collection_name,
                "documents": self.store.count(),
                "storage": self.store.data_dir,
            }
        except Exception as e:
            log.exception("Setup check failed")
            resp.media = {"status": "error", "error": str(e)}
            resp.status = falcon.HTTP_500

    async def on_post(self, req, resp):
        """POST /setup — initialize collection (idempotent)"""
        try:
            resp.media = {
                "status": "success",
                "message": f"Collection '{self.store.collection_name}' ready",
                "collection": self.store.collection_name,
                "storage": self.store.data_dir,
                "note": "ChromaDB collections are created lazily — setup makes this explicit",
            }
            resp.status = falcon.HTTP_201
        except Exception as e:
            log.exception("Setup failed")
            resp.media = {"status": "error", "error": str(e)}
            resp.status = falcon.HTTP_500


class QueryResource:

    def __init__(self, store):
        self.store = store

    async def on_post(self, req, resp):
        """POST /query — answer a question using RAG"""
        try:
            body = await req.get_media()
            query = (body.get("query") or "").strip()
            if not query:
                resp.media = {"error": "Query cannot be empty."}
                resp.status = falcon.HTTP_400
                return

            # Parametros opcionales: top_k, modelo y modalidad
            top_k = int(body.get("top_k", 5))
            model = body.get("model", "local")
            modalidad = body.get("modalidad")

            result = self.store.rag_query(query, n_results=top_k, model=model, modalidad=modalidad)
            resp.media = result
            log.info(f"Query processed: '{query[:50]}'")
        except Exception as e:
            log.exception("Query failed")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400


class KnowledgeResource:

    def __init__(self, store):
        self.store = store

    async def on_get(self, req, resp):
        """GET /knowledge — list all documents"""
        try:
            documents = self.store.get_all_documents()
            resp.media = {"documents": documents, "count": len(documents)}
        except Exception as e:
            log.exception("Failed to get documents")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400

    async def on_post(self, req, resp):
        """POST /knowledge — upload documents"""
        try:
            body = await req.get_media()
            contents = body.get("contents", [])
            # Metadatos opcionales (uno por documento)
            metadatas = body.get("metadatas")
            if not contents:
                resp.media = {"error": "No contents provided."}
                resp.status = falcon.HTTP_400
                return

            result = self.store.add_documents(contents, metadatas)
            resp.media = {"status": "success", **result}
            log.info(f"Documents uploaded: {result['added']} added, {result['skipped']} skipped")
        except Exception as e:
            log.exception("Upload failed")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400


class SingleKnowledgeResource:

    def __init__(self, store):
        self.store = store

    async def on_get(self, req, resp, doc_id):
        """GET /knowledge/{id} — get a specific document"""
        try:
            doc = self.store.get_document(doc_id)
            if doc is None:
                resp.media = {"error": "Document not found."}
                resp.status = falcon.HTTP_404
                return
            resp.media = doc
        except Exception as e:
            log.exception(f"Failed to get document {doc_id}")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400

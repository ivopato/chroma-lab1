#!/usr/bin/env python3
"""
Falcon ASGI application for the ChromaDB Knowledge Base REST API.
"""
import hashlib
import json
import logging
import os

import falcon.asgi
from chromadb import PersistentClient
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from transformers import T5ForConditionalGeneration, T5Tokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
log = logging.getLogger(__name__)

# Data directory (configurable via env var)
DATA_DIR = os.getenv('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'chromadb_data'))
COLLECTION_NAME = os.getenv('COLLECTION_NAME', 'knowledge_base')

# ---------------------------------------------------------------------------
# Startup — models are loaded once at launch, not per request.
# This takes 20–60 seconds on first run (model download), ~5–10s after that.
# The server is NOT ready until you see "Server is ready" in the logs.
# ---------------------------------------------------------------------------

log.info("=" * 60)
log.info("Starting ChromaDB Knowledge Base server...")
log.info("Loading models — do not send requests until 'Server is ready'")
log.info("=" * 60)

log.info("[1/3] Connecting to ChromaDB...")
client = PersistentClient(path=DATA_DIR, settings=Settings(allow_reset=True, anonymized_telemetry=False))
collection = client.get_or_create_collection(name=COLLECTION_NAME)
log.info(f"      ChromaDB ready — collection '{COLLECTION_NAME}' at {DATA_DIR}")

log.info("[2/3] Loading embedding model (all-MiniLM-L6-v2)...")
log.info("      Downloading ~90MB on first run...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
log.info("      Embedding model ready")

log.info("[3/3] Loading generation model (flan-t5-small)...")
log.info("      Downloading ~300MB on first run — this is the slowest step...")
_model_name = "google/flan-t5-small"
_tokenizer = T5Tokenizer.from_pretrained(_model_name)
_generator = T5ForConditionalGeneration.from_pretrained(_model_name)
log.info("      Generation model ready")

log.info("=" * 60)
log.info("Server is ready — you can now send requests")
log.info("=" * 60)


def generate_answer(input_text):
    # flan-t5-small max input is 512 tokens; context is truncated if longer
    inputs = _tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
    outputs = _generator.generate(**inputs, max_new_tokens=200)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True)


def generate_id(content):
    """Generate document ID from content hash."""
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


class LoggingMiddleware:
    """Middleware for request/response logging."""

    async def process_request(self, req, resp):
        log.info(f"Request: {req.method} {req.uri}")

    async def process_response(self, req, resp, resource, req_succeeded):
        log.info(f"Response: {resp.status} for {req.method} {req.uri}")


class HealthResource:
    """Health check endpoint."""

    async def on_get(self, req, resp):
        """GET /health - Check API health."""
        try:
            # Check if collection is accessible
            count = collection.count()
            resp.media = {
                'status': 'healthy',
                'database': 'connected',
                'documents': count,
            }
            resp.status = falcon.HTTP_200
        except Exception as e:
            log.exception("Health check failed")
            resp.media = {'status': 'unhealthy', 'error': str(e)}
            resp.status = falcon.HTTP_503


class QueryResource:
    """Query endpoint for RAG-based question answering."""

    async def on_post(self, req, resp):
        """POST /query - Answer questions using RAG."""
        try:
            raw_json = await req.bounded_stream.read()
            request_data = json.loads(raw_json)

            query = request_data.get("query", "")
            if not query:
                resp.media = {"error": "Query cannot be empty."}
                resp.status = falcon.HTTP_400
                return

            # Generate query embedding
            query_embedding = embedding_model.encode(query)

            # Retrieve the top 3 most semantically similar documents
            results = collection.query(query_embeddings=[query_embedding], n_results=3)
            documents = results["documents"][0] if results["documents"] else []

            # Combine documents into context
            context = " ".join(documents) if documents else ""

            # Generate response — flan-t5 understands this instruction format
            # and returns only the answer (not the full input repeated back)
            input_text = f"Answer the following question based on the context.\n\nContext: {context}\n\nQuestion: {query}"
            generated_response = generate_answer(input_text)

            resp.media = {
                "query": query,
                "context": context,
                "answer": generated_response,
            }
            resp.status = falcon.HTTP_200
            log.info(f"Query processed: '{query[:50]}...'")

        except Exception as e:
            log.exception("Query failed")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400


class KnowledgeResource:
    """Knowledge base collection resource."""

    async def on_post(self, req, resp):
        """POST /knowledge - Upload new documents."""
        try:
            raw_json = await req.bounded_stream.read()
            request_data = json.loads(raw_json)

            contents = request_data.get("contents", [])
            if not contents:
                resp.media = {"error": "No contents provided."}
                resp.status = falcon.HTTP_400
                return

            doc_ids = []
            new_contents = []
            skipped = 0

            # Check for duplicates
            for content in contents:
                doc_id = generate_id(content)
                results = collection.get(ids=[doc_id])
                if not results or len(results["documents"]) == 0:
                    doc_ids.append(doc_id)
                    new_contents.append(content)
                else:
                    skipped += 1

            # Upload new documents
            added = 0
            if new_contents:
                embeddings = embedding_model.encode(new_contents)
                collection.add(ids=doc_ids, documents=new_contents, embeddings=embeddings)
                added = len(new_contents)

            resp.media = {
                "status": "success",
                "added": added,
                "skipped": skipped,
            }
            resp.status = falcon.HTTP_200
            log.info(f"Documents uploaded: {added} added, {skipped} skipped")

        except Exception as e:
            log.exception("Upload failed")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400

    async def on_get(self, req, resp):
        """GET /knowledge - Retrieve all documents."""
        try:
            knowledge = collection.get()
            ids = knowledge["ids"]
            contents = knowledge["documents"]

            documents = []
            for i in range(len(ids)):
                documents.append({
                    "id": ids[i],
                    "content": contents[i],
                })

            resp.media = {
                "documents": documents,
                "count": len(documents),
            }
            resp.status = falcon.HTTP_200
            log.info(f"Retrieved {len(documents)} documents")

        except Exception as e:
            log.exception("Failed to get documents")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400


class SingleKnowledgeResource:
    """Single document resource."""

    async def on_get(self, req, resp, doc_id):
        """GET /knowledge/{id} - Get a specific document."""
        try:
            results = collection.get(ids=[doc_id])
            if not results or len(results["documents"]) == 0:
                resp.media = {"error": "Document not found."}
                resp.status = falcon.HTTP_404
                return

            content = results["documents"][0]
            resp.media = {"id": doc_id, "content": content}
            resp.status = falcon.HTTP_200

        except Exception as e:
            log.exception(f"Failed to get document {doc_id}")
            resp.media = {"error": str(e)}
            resp.status = falcon.HTTP_400


class SetupResource:
    """
    Admin — explicitly create (or verify) the ChromaDB collection.

    ChromaDB creates collections lazily on first use, but calling setup makes
    the initialization explicit and intentional — the same pattern used across
    all repos in this project.
    """

    async def on_get(self, req, resp):
        """GET /setup — check collection status"""
        try:
            count = collection.count()
            resp.media = {
                'status': 'ready',
                'collection': COLLECTION_NAME,
                'documents': count,
                'storage': DATA_DIR,
            }
            resp.status = falcon.HTTP_200
        except Exception as e:
            log.exception("Setup check failed")
            resp.media = {'status': 'error', 'error': str(e)}
            resp.status = falcon.HTTP_500

    async def on_post(self, req, resp):
        """POST /setup — initialize collection"""
        try:
            # get_or_create_collection is idempotent — safe to call repeatedly
            col = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={'description': 'Knowledge base for RAG queries'},
            )
            resp.media = {
                'status': 'success',
                'message': f"Collection '{COLLECTION_NAME}' ready",
                'collection': COLLECTION_NAME,
                'storage': DATA_DIR,
                'note': 'ChromaDB collections are created lazily — setup makes this explicit',
            }
            resp.status = falcon.HTTP_201
        except Exception as e:
            log.exception("Setup failed")
            resp.media = {'status': 'error', 'error': str(e)}
            resp.status = falcon.HTTP_500


# Initialize Falcon app
app = falcon.asgi.App(middleware=[LoggingMiddleware()])
app.add_route("/health",           HealthResource())
app.add_route("/setup",            SetupResource())
app.add_route("/query",            QueryResource())
app.add_route("/knowledge",        KnowledgeResource())
app.add_route("/knowledge/{doc_id}", SingleKnowledgeResource())

log.info("Routes:")
log.info("  GET  /health")
log.info("  POST /setup              — initialize collection")
log.info("  POST /knowledge          — upload documents")
log.info("  GET  /knowledge          — list all documents")
log.info("  GET  /knowledge/{id}     — get a document")
log.info("  POST /query              — query knowledge base (RAG)")

log.info("Falcon application initialized with routes:")
log.info("  GET  /health")
log.info("  POST /query")
log.info("  GET  /knowledge")
log.info("  POST /knowledge")
log.info("  GET  /knowledge/{id}")

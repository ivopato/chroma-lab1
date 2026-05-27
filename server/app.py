#!/usr/bin/env python3
import logging
import os

import falcon.asgi

from model import ChromaStore
from resources import (
    HealthResource,
    SetupResource,
    QueryResource,
    KnowledgeResource,
    SingleKnowledgeResource,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
log = logging.getLogger(__name__)

DATA_DIR        = os.getenv("DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "chromadb_data"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "knowledge_base")


class LoggingMiddleware:
    async def process_request(self, req, resp):
        log.info(f"Request: {req.method} {req.uri}")

    async def process_response(self, req, resp, resource, req_succeeded):
        log.info(f"Response: {resp.status} for {req.method} {req.uri}")


def create_app():
    log.info("=" * 60)
    log.info("Starting ChromaDB Knowledge Base server...")
    log.info("Loading models — do not send requests until 'Server is ready'")
    log.info("=" * 60)

    store = ChromaStore(DATA_DIR, COLLECTION_NAME)

    log.info("=" * 60)
    log.info("Server is ready — you can now send requests")
    log.info("=" * 60)

    app = falcon.asgi.App(middleware=[LoggingMiddleware()])

    app.add_route("/health",                 HealthResource(store))
    app.add_route("/setup",                  SetupResource(store))
    app.add_route("/query",                  QueryResource(store))
    app.add_route("/knowledge",              KnowledgeResource(store))
    app.add_route("/knowledge/{doc_id}",     SingleKnowledgeResource(store))

    log.info("Routes:")
    log.info("  GET    /health")
    log.info("  GET    /setup                — collection status")
    log.info("  POST   /setup                — initialize collection")
    log.info("  POST   /knowledge            — upload documents")
    log.info("  GET    /knowledge            — list all documents")
    log.info("  GET    /knowledge/{id}       — get a document")
    log.info("  POST   /query                — RAG query")

    return app


app = create_app()

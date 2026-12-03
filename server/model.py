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

    def add_documents(self, contents, metadatas=None):
        """Embed and store new documents, skipping duplicates."""
        # Si no mandan metadatos, usamos None por cada documento
        if not metadatas:
            metadatas = [None] * len(contents)

        doc_ids = []
        new_contents = []
        new_metadatas = []
        skipped = 0

        for content, metadata in zip(contents, metadatas):
            doc_id = self._generate_id(content)
            existing = self.collection.get(ids=[doc_id])
            if not existing or len(existing["documents"]) == 0:
                doc_ids.append(doc_id)
                new_contents.append(content)
                new_metadatas.append(metadata)
            else:
                skipped += 1

        added = 0
        if new_contents:
            # Generamos los embeddings con SentenceTransformer y los guardamos junto al documento
            embeddings = self.embedder.encode(new_contents)
            # ChromaDB no acepta metadatos vacios, solo los mandamos si todos los documentos traen
            if all(new_metadatas):
                self.collection.add(ids=doc_ids, documents=new_contents,
                                    embeddings=embeddings, metadatas=new_metadatas)
            else:
                self.collection.add(ids=doc_ids, documents=new_contents, embeddings=embeddings)
            added = len(new_contents)

        return {"added": added, "skipped": skipped}

    def get_all_documents(self):
        knowledge = self.collection.get()
        return [
            {"id": id_, "content": content, "metadata": metadata}
            for id_, content, metadata in zip(knowledge["ids"], knowledge["documents"], knowledge["metadatas"])
        ]

    def get_document(self, doc_id):
        results = self.collection.get(ids=[doc_id])
        if not results or len(results["documents"]) == 0:
            return None
        return {"id": doc_id, "content": results["documents"][0], "metadata": results["metadatas"][0]}

    def count(self):
        return self.collection.count()

    # -------------------------------------------------------------------------
    # RAG query
    # -------------------------------------------------------------------------

    def rag_query(self, query, n_results=5, model="local", modalidad=None):
        """Embed query → retrieve top-k documents → generate grounded answer."""
        # 1) Convertimos la pregunta en embedding
        query_embedding = self.embedder.encode(query)

        # 2) Filtro opcional por metadatos (Presencial / En linea)
        where = {"modalidad": modalidad} if modalidad else None

        # 3) Buscamos los top_k documentos mas parecidos
        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=n_results, where=where
        )
        documents = results["documents"][0] if results["documents"] else []

        # Cada documento (grupo) en su propia linea para que el modelo los distinga
        context = "\n".join(f"- {doc}" for doc in documents)

        # 4) Generamos la respuesta con el modelo elegido
        if model == "claude":
            answer = self._answer_with_claude(context, query)
        else:
            answer = self._answer_with_local(context, query)

        return {
            "query": query,
            "model": model,
            "top_k": n_results,
            "context": context,
            "answer": answer,
        }

    def _answer_with_local(self, context, query):
        """Respuesta con el modelo local flan-t5-base (solo entiende bien ingles)."""
        input_text = (
            "You are a university schedule advisor. Using ONLY the course groups in the context, "
            "recommend groups (subject, group code, days and hours) that satisfy the student's request. "
            "Do not pick two groups that overlap in time.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}"
        )
        # flan-t5 solo acepta 512 tokens, por eso con top_k grande se corta el contexto
        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
        outputs = self.generator.generate(**inputs, max_new_tokens=200)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def _answer_with_claude(self, context, query):
        """Respuesta con un modelo comercial (Claude) usando su API."""
        # Importamos aqui para que el servidor funcione aunque no se use Claude
        import anthropic

        # Lee la llave de la variable de entorno ANTHROPIC_API_KEY
        client = anthropic.Anthropic()

        system_prompt = (
            "Eres un asesor academico del ITESO. Recibes una lista de grupos de la oferta de "
            "asignaturas del proximo semestre y la peticion de un estudiante. "
            "Arma un horario recomendado usando SOLO los grupos del contexto: "
            "respeta las restricciones de horario, materias y modalidad (presencial o en linea) "
            "que pida el estudiante, y no elijas grupos que se empalmen. "
            "Responde en espanol con una tabla (materia, grupo, profesor, dias, horario, salon) "
            "y una breve justificacion. Si algo no se puede cumplir con el contexto, dilo."
        )

        response = client.beta.messages.create(
            model="claude-opus-5-5",
            max_tokens=4000,
            # Si el modelo rechaza la peticion, la API reintenta con otro modelo automaticamente
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=system_prompt,
            messages=[{
                "role": "user",
                "content": f"Grupos disponibles:\n{context}\n\nPeticion: {query}",
            }],
        )
        # Juntamos solo los bloques de texto de la respuesta
        return "".join(block.text for block in response.content if block.type == "text")

    # -------------------------------------------------------------------------

    def _generate_id(self, content):
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

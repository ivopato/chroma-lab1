# ITESO BDNR - ChromaDB Sample

A sample knowledge base application demonstrating ChromaDB vector database patterns with RAG (Retrieval-Augmented Generation) and a REST API architecture.

## Architecture

```
┌────────────┐       ┌────────────┐       ┌────────────┐
│   Client   │ HTTP  │   Server   │       │  ChromaDB  │
│   (CLI)    │ ────► │ (REST API) │ ────► │  (Local)   │
└────────────┘       └────────────┘       └────────────┘
     client/              server/          ./chromadb_data
```

- **Client**: CLI tool that makes HTTP requests to the API
- **Server**: REST API (Falcon) with embedded ChromaDB, SentenceTransformer, and flan-t5-base
- **Database**: ChromaDB using local persistent storage

## Project Structure

```
iteso-bdnr-chromadb-sample/
├── server/
│   ├── app.py              # Falcon application and routes
│   ├── resources.py        # REST endpoint handlers
│   └── model.py            # ChromaDB operations and ML models (ChromaStore)
├── client/
│   └── cli.py              # Command-line interface
├── data/
│   └── sample.json         # 20 documents covering NoSQL concepts
├── examples/
│   ├── chromadb_local.py   # Local ChromaDB usage
│   └── chromadb_docker.py  # Docker ChromaDB usage
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.9+
- ~500MB disk space (for ML models)

**Note**: ChromaDB runs embedded in the server — no Docker required.

## Setup

You will need **2 terminal windows**: one for the server, one for the CLI.

### Step 1: Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate        # Linux/Mac
# .\venv\Scripts\Activate.ps1   # Windows

pip install -r requirements.txt
```

### Step 2: Start the API Server

```bash
cd server
uvicorn app:app --reload --port 8001
```

**The server is NOT ready until you see `Server is ready` in the logs.** Model loading takes 20–60 seconds on first run (model download), ~5–10s after that:

```
[1/3] Connecting to ChromaDB...
[2/3] Loading embedding model (all-MiniLM-L6-v2)...
[3/3] Loading generation model (flan-t5-base)...
Server is ready — you can now send requests
```

### Step 3: Initialize and Load Data

Open a new terminal:

```bash
cd client
source ../venv/bin/activate

python cli.py status
python cli.py setup
python cli.py upload --file ../data/sample.json
```

### Step 4: Query the Knowledge Base

```bash
python cli.py query --query "What is the CAP theorem?"
python cli.py query --query "How does Cassandra handle queries?"
python cli.py query --query "What is RAG and how does it work?"
```

## CLI Commands

### Admin

| Command | Description |
|---------|-------------|
| `status` | Check if API is running |
| `setup` | Initialize ChromaDB collection (run once) |

### Knowledge Base Actions

| Command | Description |
|---------|-------------|
| `upload --file FILE` | Upload documents from JSON file |
| `list` | List all documents |
| `get --id ID` | Get a specific document |
| `query --query TEXT` | Query the knowledge base (RAG) |

### Sample Queries

```bash
python cli.py query --query "What is the CAP theorem?"
python cli.py query --query "How does Cassandra handle queries?"
python cli.py query --query "What is the difference between SQL and NoSQL?"
python cli.py query --query "How do indexes work in MongoDB?"
python cli.py query --query "What is a graph database good for?"
python cli.py query --query "What is RAG and how does it work?"
python cli.py query --query "What are vector embeddings?"
python cli.py query --query "Why do NoSQL databases use denormalization?"
python cli.py query --query "How does Dgraph store relationships?"
python cli.py query --query "What is eventual consistency?"
```

## Recomendador de horario (oferta.csv)

```bash
# Cargar la oferta de asignaturas (cada grupo = 1 documento con embedding + metadatos)
python cli.py upload --file ../data/oferta.csv

# Probar get
python cli.py list
python cli.py get --id <doc-id>

# Preguntar (top_k, modelo y filtro de modalidad opcionales)
python cli.py query -q "Quiero Comunicacion oral y escrita los sabados" -k 5 --modalidad "En linea"
python cli.py query -q "Arma mi horario con Bases de datos no relacionales y Redes, solo en la tarde" -k 15 --model claude
```

- `--top-k / -k`: cuantos grupos recuperar de ChromaDB (default 5)
- `--model / -m`: `local` (flan-t5-base) o `claude` (requiere `ANTHROPIC_API_KEY` en la terminal del servidor)
- `--modalidad`: `Presencial`, `En linea` o `Mixta`

## How RAG Works

```
Upload:  document → SentenceTransformer → embedding → ChromaDB
Query:   question → SentenceTransformer → embedding → similarity search → top 3 docs
                                                                              ↓
                                                              flan-t5-base → answer
```

1. **Upload**: Documents are embedded using SentenceTransformer and stored in ChromaDB
2. **Query**: The question is embedded and the 3 most semantically similar documents are retrieved
3. **Generate**: Retrieved context + question are passed to flan-t5-base which generates a grounded answer

## Sample Data Format

Documents are JSON arrays with `content` and optional `metadata`:

```json
[
    {
        "content": "Apache Cassandra is a wide-column NoSQL database...",
        "metadata": {"topic": "cassandra", "subtopic": "overview"}
    }
]
```

The included `data/sample.json` contains 20 documents covering NoSQL concepts, Cassandra, MongoDB, Dgraph, ChromaDB, RAG, and vector embeddings.

## REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/setup` | Initialize collection |
| POST | `/knowledge` | Upload documents |
| GET | `/knowledge` | List all documents |
| GET | `/knowledge/{id}` | Get a specific document |
| POST | `/query` | Query with RAG |

### Example API Calls

```bash
curl http://localhost:8001/health
curl -X POST http://localhost:8001/setup

curl -X POST http://localhost:8001/knowledge \
  -H "Content-Type: application/json" \
  -d '{"contents": ["Cassandra is a wide-column NoSQL database designed for high availability."]}'

curl http://localhost:8001/knowledge

curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Cassandra?"}'
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_URL` | `http://localhost:8001` | API URL (for client) |
| `DATA_DIR` | `../chromadb_data` | ChromaDB storage path (for server) |
| `COLLECTION_NAME` | `knowledge_base` | ChromaDB collection name |

## Standalone Examples

```bash
# Local ChromaDB example (no server needed)
cd examples && python chromadb_local.py

# Docker ChromaDB example
docker run -d -p 8000:8000 --name chromadb chromadb/chroma
python chromadb_docker.py
```

## Troubleshooting

**"Cannot connect to API"** — wait for `Server is ready` in the server terminal before sending requests

**"Model download taking long"** — first run downloads ~1.1GB (~90MB embedding + ~990MB flan-t5-base), only happens once

**"Out of memory"** — ML models require ~2GB RAM, close other applications if needed

**"No documents found"** — run `setup` then `upload --file ../data/sample.json`

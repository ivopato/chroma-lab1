#!/usr/bin/env python3
"""
CLI client for the ChromaDB Knowledge Base REST API.
"""
import argparse
import csv
import json
import os
import sys

import requests

# API base URL from environment or default
API_URL = os.getenv('API_URL', 'http://localhost:8001')

# Data directory (relative to project root)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def print_error(message):
    """Print error message to stderr."""
    print(f"ERROR: {message}", file=sys.stderr)


def setup():
    """Initialize the ChromaDB collection."""
    try:
        response = requests.post(f"{API_URL}/setup", timeout=30)
        if response.ok:
            data = response.json()
            print(f"OK: {data.get('message')}")
            print(f"Collection: {data.get('collection')}")
            print(f"Storage:    {data.get('storage')}")
            print(f"Note: {data.get('note')}")
        else:
            print_error(f"Setup failed: {response.text}")
            sys.exit(1)
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to API at {API_URL}")
        sys.exit(1)


def status():
    """Check API health status."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=10)
        if response.ok:
            data = response.json()
            print(f"API Status: {data.get('status', 'unknown')}")
            print(f"Database:   {data.get('database', 'unknown')}")
            print(f"Documents:  {data.get('documents', 0)}")
        else:
            print_error(f"API returned status {response.status_code}")
            sys.exit(1)
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to API at {API_URL}")
        sys.exit(1)


def csv_row_to_document(row):
    """Convierte un renglon de oferta.csv en un texto (para el embedding) y sus metadatos."""
    # Revisamos los salones de cada sesion: todos "EN LINEA" = en linea,
    # algunos = mixta (hibrida), ninguno = presencial
    salones = [s.strip().upper() for s in row["salones"].split("|")]
    en_linea = [s == "EN LINEA" for s in salones]
    if all(en_linea):
        modalidad = "En linea"
    elif any(en_linea):
        modalidad = "Mixta"
    else:
        modalidad = "Presencial"

    # Texto descriptivo: esto es lo que se convierte en embedding
    content = (
        f"Materia: {row['asignatura']} ({row['codigo']}). "
        f"Area: {row['area']}. Grupo: {row['grupo']}. "
        f"Profesor: {row['profesor']}. Creditos: {row['creditos']}. "
        f"Dias: {row['dias']}. Horario: {row['horarios']}. "
        f"Modalidad: {modalidad}. Salon: {row['salones']}. Idioma: {row['idioma']}. "
        f"Periodo: {row['periodo']}."
    )

    # Metadatos para poder filtrar en ChromaDB
    metadata = {
        "codigo": row["codigo"],
        "asignatura": row["asignatura"],
        "grupo": row["grupo"],
        "profesor": row["profesor"],
        "dias": row["dias"],
        "modalidad": modalidad,
    }
    return content, metadata


def load_csv(file_path):
    """Lee el CSV de la oferta y regresa listas de contenidos y metadatos."""
    contents, metadatas = [], []
    # utf-8-sig quita el BOM que trae el archivo al inicio
    with open(file_path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            content, metadata = csv_row_to_document(row)
            contents.append(content)
            metadatas.append(metadata)
    return contents, metadatas


def upload_documents(file_path):
    """Upload documents from JSON or CSV file."""
    if not os.path.exists(file_path):
        print_error(f"File not found: {file_path}")
        sys.exit(1)

    try:
        # Soportamos CSV (oferta de asignaturas) y JSON (formato original)
        if file_path.lower().endswith('.csv'):
            contents, metadatas = load_csv(file_path)
        else:
            with open(file_path, 'r') as f:
                documents = json.load(f)
            contents = [doc["content"] for doc in documents]
            metadatas = [doc.get("metadata") for doc in documents]

        print(f"Uploading {len(contents)} documents (this may take a moment)...")
        response = requests.post(
            f"{API_URL}/knowledge",
            json={"contents": contents, "metadatas": metadatas},
            timeout=600  # generar embeddings de ~600 documentos tarda un poco
        )

        if response.ok:
            data = response.json()
            print(f"SUCCESS: {data.get('added', 0)} documents added, {data.get('skipped', 0)} skipped")
        else:
            print_error(f"Upload failed: {response.text}")
            sys.exit(1)

    except json.JSONDecodeError:
        print_error("Invalid JSON file")
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to API at {API_URL}")
        sys.exit(1)


def list_documents():
    """List all documents."""
    try:
        response = requests.get(f"{API_URL}/knowledge", timeout=30)
        if response.ok:
            data = response.json()
            documents = data.get('documents', [])

            if not documents:
                print("No documents found.")
                return

            print(f"Documents ({len(documents)}):\n")
            for doc in documents:
                doc_id = doc.get('id', '')[:16] + '...'
                content = doc.get('content', '')[:60]
                if len(doc.get('content', '')) > 60:
                    content += '...'
                print(f"  [{doc_id}] {content}")

            print(f"\nTotal: {len(documents)} document(s)")
        else:
            print_error(f"Failed to get documents: {response.text}")
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to API at {API_URL}")
        sys.exit(1)


def get_document(doc_id):
    """Get a specific document by ID."""
    try:
        response = requests.get(f"{API_URL}/knowledge/{doc_id}", timeout=10)
        if response.ok:
            doc = response.json()
            print(f"ID:      {doc.get('id', '')}")
            print(f"Content: {doc.get('content', '')}")
            print(f"Metadata: {doc.get('metadata')}")
        elif response.status_code == 404:
            print_error("Document not found")
        else:
            print_error(f"Failed to get document: {response.text}")
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to API at {API_URL}")
        sys.exit(1)


def query_knowledge(query_text, top_k=5, model="local", modalidad=None):
    """Query the knowledge base."""
    try:
        payload = {"query": query_text, "top_k": top_k, "model": model}
        if modalidad:
            payload["modalidad"] = modalidad

        response = requests.post(
            f"{API_URL}/query",
            json=payload,
            timeout=300  # Claude puede tardar mas que el modelo local
        )

        if response.ok:
            data = response.json()
            print(f"Query:   {data.get('query', '')}")
            print(f"Model:   {data.get('model')}   top_k: {data.get('top_k')}")
            # Mostramos todos los grupos recuperados (el contexto)
            print(f"\nContext (documentos recuperados):\n{data.get('context', 'None')}")
            print(f"\nAnswer:\n{data.get('answer', 'No answer')}")
        else:
            print_error(f"Query failed: {response.text}")
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to API at {API_URL}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='ChromaDB CLI - Client for the Knowledge Base REST API',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py status                              # Check API health
  python cli.py upload --file ../data/oferta.csv    # Upload course offering (CSV)
  python cli.py list                                # List all documents
  python cli.py get --id <doc-id>                   # Get a specific document
  python cli.py query -q "Materias en linea los sabados" -k 10 --model claude
        """
    )

    subparsers = parser.add_subparsers(dest='command', required=True)

    # Status command
    subparsers.add_parser('status', help='Check API health status')

    # Setup command
    subparsers.add_parser('setup', help='Initialize ChromaDB collection (run once)')

    # Upload command
    upload_parser = subparsers.add_parser('upload', help='Upload documents from JSON file')
    upload_parser.add_argument('--file', '-f', required=True, help='Path to JSON file')

    # List command
    subparsers.add_parser('list', help='List all documents')

    # Get command
    get_parser = subparsers.add_parser('get', help='Get a specific document')
    get_parser.add_argument('--id', '-i', required=True, help='Document ID')

    # Query command
    query_parser = subparsers.add_parser('query', help='Query the knowledge base')
    query_parser.add_argument('--query', '-q', required=True, help='Query text')
    # Cuantos documentos recuperar de ChromaDB
    query_parser.add_argument('--top-k', '-k', type=int, default=5, help='Number of documents to retrieve')
    # Modelo que genera la respuesta: local (flan-t5) o claude (API comercial)
    query_parser.add_argument('--model', '-m', choices=['local', 'claude'], default='local', help='Generation model')
    # Filtro opcional por modalidad
    query_parser.add_argument('--modalidad', choices=['Presencial', 'En linea', 'Mixta'], help='Filter by modality')

    args = parser.parse_args()

    if args.command == 'status':
        status()
    elif args.command == 'setup':
        setup()
    elif args.command == 'upload':
        upload_documents(args.file)
    elif args.command == 'list':
        list_documents()
    elif args.command == 'get':
        get_document(args.id)
    elif args.command == 'query':
        query_knowledge(args.query, args.top_k, args.model, args.modalidad)


if __name__ == '__main__':
    main()

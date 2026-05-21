#!/usr/bin/env python3
"""
CLI client for the ChromaDB Knowledge Base REST API.
"""
import argparse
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


def upload_documents(file_path):
    """Upload documents from JSON file."""
    if not os.path.exists(file_path):
        print_error(f"File not found: {file_path}")
        sys.exit(1)

    try:
        with open(file_path, 'r') as f:
            documents = json.load(f)

        contents = [doc["content"] for doc in documents]

        response = requests.post(
            f"{API_URL}/knowledge",
            json={"contents": contents},
            timeout=60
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
        elif response.status_code == 404:
            print_error("Document not found")
        else:
            print_error(f"Failed to get document: {response.text}")
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to API at {API_URL}")
        sys.exit(1)


def query_knowledge(query_text):
    """Query the knowledge base."""
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={"query": query_text},
            timeout=60
        )

        if response.ok:
            data = response.json()
            print(f"Query:   {data.get('query', '')}")
            print(f"\nContext: {data.get('context', 'None')[:200]}...")
            print(f"\nAnswer:  {data.get('answer', 'No answer')}")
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
  python cli.py upload --file ../data/sample.json   # Upload documents
  python cli.py list                                # List all documents
  python cli.py get --id <doc-id>                   # Get a specific document
  python cli.py query --query "What is Python?"    # Query the knowledge base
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
        query_knowledge(args.query)


if __name__ == '__main__':
    main()

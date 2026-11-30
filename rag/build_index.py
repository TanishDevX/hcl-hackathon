"""CLI entrypoint for `python -m rag.build_index`."""

from rag.store import build_index

if __name__ == "__main__":
    info = build_index()
    print(f"Index built: {info}")

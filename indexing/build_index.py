"""
离线索引编排：串联 loader → chunker → embed → store

用法：
    # 全量索引（LangChain 文档 + GitHub Issues）
    python -m indexing.build_index

    # 仅索引前 10 页（测试用）
    python -m indexing.build_index --max-pages 10

    # 不从零开始，追加新文档
    python -m indexing.build_index --no-clear
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indexing.loader import load_documents
from indexing.chunker import DocumentChunker
from indexing.vectorstore import IndexBuilder
from config import config


def main():
    import argparse
    parser = argparse.ArgumentParser(description="构建 doc-qa-assistant 离线索引")
    parser.add_argument("--max-pages", type=int, default=0,
                        help="LangChain 文档最大页数（0=全量）")
    parser.add_argument("--max-issues", type=int, default=50,
                        help="GitHub Issues 最大条数")
    parser.add_argument("--no-clear", action="store_true",
                        help="不清空已有索引，追加新文档")
    parser.add_argument("--notebooks", nargs="*", default=[],
                        help="额外 .ipynb 文件路径")
    parser.add_argument("--files", nargs="*", default=[],
                        help="额外文件路径（PDF/Word/图片/音频）")
    parser.add_argument("--include-source", action="store_true",
                        help="索引 langchain-core + langchain-openai 源码 API docstring")
    parser.add_argument("--refresh", action="store_true",
                        help="跳过本地缓存，强制从远程重新抓取文档")
    args = parser.parse_args()

    print("=" * 60)
    print("[BUILD] doc-qa-assistant offline indexing")
    print("=" * 60)

    # -- Step 1: Content fetch --
    print("\n-- Step 1: Content fetch --")
    documents = load_documents(
        llms_max_pages=args.max_pages,
        github_max_issues=args.max_issues,
        github_token=config.github_token,
        notebook_paths=args.notebooks,
        extra_files=args.files,
        include_source=args.include_source,
        refresh=args.refresh,
    )
    if not documents:
        print("[ERROR] No documents loaded, exiting")
        return
    print(f"\n[STATS] Loaded {len(documents)} documents")

    # -- Step 2: Chunking --
    print("\n-- Step 2: Chunking --")
    chunker = DocumentChunker(
        chunk_size=config.chunk.chunk_size,
        chunk_overlap=config.chunk.chunk_overlap,
        separators=config.chunk.separators,
    )
    chunks = chunker.chunk_documents(documents)
    print(f"[STATS] Generated {len(chunks)} chunks")

    # -- Step 3: Embedding + Indexing --
    print("\n-- Step 3: Embedding + Indexing --")
    indexer = IndexBuilder(
        persist_dir=config.index.chroma_persist_dir,
        collection_name=config.index.collection_name,
        embedding_model=config.embedding.model,
        dashscope_api_key=config.dashscope_api_key,
        dashscope_base_url=config.dashscope_base_url,
    )
    indexer.build(chunks, clear_existing=not args.no_clear)

    print("\n" + "=" * 60)
    print("[DONE] Index build complete!")
    print(f"   Documents: {len(documents)}")
    print(f"   Chunks:    {len(chunks)}")
    print(f"   Chroma:    {config.index.chroma_persist_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

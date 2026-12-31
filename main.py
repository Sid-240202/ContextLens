import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


if __package__:
    from .RAG.config import DEFAULT_DOCUMENT
else:
    from RAG.config import DEFAULT_DOCUMENT

WEB_HOST = "127.0.0.1"
WEB_PORT = 7860


def run_web(port: int) -> None:
    import gradio as gr
    import uvicorn

    if __package__:
        from .server.backend import app
        from .server.ui import build_ui
    else:
        from server.backend import app
        from server.ui import build_ui

    base_url = f"http://{WEB_HOST}:{port}"
    app = gr.mount_gradio_app(
        app, build_ui(base_url=base_url), path="/", server_name=WEB_HOST, server_port=port
    )
    uvicorn.run(app, host=WEB_HOST, port=port)


def run_cli(document_path: Path | None, parser: argparse.ArgumentParser) -> None:
    document = (document_path or DEFAULT_DOCUMENT).expanduser()
    if not document.is_file():
        parser.error(f"Document file does not exist: {document}")

    if __package__:
        from .RAG.pipeline import RAGPipeline
    else:
        from RAG.pipeline import RAGPipeline

    pipeline = RAGPipeline()
    if document_path is None:
        pipeline.ingest([document])
        pipeline.query()
    else:
        # Keep the project's default index separate from an explicitly selected file.
        with TemporaryDirectory(prefix="rag-cli-") as index_dir:
            pipeline.ingest([document], index_dir=index_dir)
            pipeline.query()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG web app or ask the saved CLI question.")
    parser.add_argument(
        "document", nargs="?", type=Path, help="Use this document in CLI mode"
    )
    parser.add_argument("--cli", action="store_true", help="Ask the question in RAG/prompts.py")
    parser.add_argument("--port", type=int, default=WEB_PORT, help="Web port (default: %(default)s)")
    args = parser.parse_args()
    if args.cli or args.document is not None:
        run_cli(args.document, parser)
    else:
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        run_web(args.port)


if __name__ == "__main__":
    main()

import argparse
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


class EntryTests(unittest.TestCase):
    @patch("RAG.pipeline.RAGPipeline")
    def test_cli_default_and_temporary_indexes(self, factory):
        parser = argparse.ArgumentParser()
        with tempfile.TemporaryDirectory() as folder:
            document = Path(folder) / "test.pdf"
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main.run_cli(document, parser)
            document.touch()
            with patch.object(main, "DEFAULT_DOCUMENT", document):
                main.run_cli(None, parser)
            factory.return_value.ingest.assert_called_once_with([document])
            main.run_cli(document, parser)
            index = factory.return_value.ingest.call_args.kwargs["index_dir"]
            self.assertFalse(Path(index).exists())
            self.assertEqual(factory.return_value.query.call_count, 2)

    def test_dispatch_and_port_boundaries(self):
        with patch.object(main, "run_web") as web, patch.object(main, "run_cli") as cli:
            with patch.object(sys, "argv", ["main.py", "--port", "9000"]):
                main.main()
                web.assert_called_once_with(9000)
            with patch.object(sys, "argv", ["main.py", "--cli"]):
                main.main()
                cli.assert_called_once()
            with patch.object(sys, "argv", ["main.py", "--port", "65536"]), \
                    patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main.main()

    @patch("uvicorn.run")
    @patch("gradio.mount_gradio_app")
    @patch("server.ui.build_ui")
    def test_web_mount(self, build, mount, run):
        main.run_web(9001)
        build.assert_called_once_with(base_url="http://127.0.0.1:9001")
        run.assert_called_once_with(mount.return_value, host="127.0.0.1", port=9001)

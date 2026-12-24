"""Create searchable passages from the NIST framework's requirement tables."""

import re

from llama_index.core.node_parser import SentenceSplitter, get_leaf_nodes
from llama_index.core.schema import Document, TextNode
from llama_index.core.utils import get_tokenizer


# A category heading, table footer or new section ends the preceding requirement.
BOUNDARY = re.compile(
    r"^(?:(?P<identifier>(?:GOVERN|MAP|MEASURE|MANAGE) \d+(?:\.\d+)?):"
    r"|Categories Subcategories|Continued on next page|Page \d+$|\d+\.\d+ [A-Z])",
    re.MULTILINE,
)


def requirement_nodes(documents, parser, leaf_size, overlap):
    """Keep each numbered requirement together and use ordinary chunks for other text."""
    vocabulary = {}
    for doc in documents:
        words = vocabulary.setdefault(doc.metadata.get("file_path", doc.doc_id), set())
        words.update(re.findall(r"\b[a-z]+(?:-[a-z]+)*\b", doc.text.lower()))

    nodes = []
    tokenizer = get_tokenizer()
    for doc in documents:
        words = vocabulary[doc.metadata.get("file_path", doc.doc_id)]
        matches = list(BOUNDARY.finditer(doc.text))
        start = 0
        for i, match in enumerate(matches):
            identifier = match.group("identifier")
            if not identifier or "." not in identifier:
                continue
            prose = doc.text[start:match.start()].strip()
            if prose:
                section = Document(metadata=dict(doc.metadata), text=prose)
                nodes.extend(get_leaf_nodes(parser.get_nodes_from_documents([section])))
            start = matches[i + 1].start() if i + 1 < len(matches) else len(doc.text)
            body = doc.text[match.end():start]

            def repair(word):
                """Join a wrapped word when the same spelling occurs in this document."""
                left, right = word.groups()
                joined = left + right
                hyphenated = left + "-" + right
                return joined if joined.lower() in words and hyphenated.lower() not in words else hyphenated

            body = re.sub(r"([A-Za-z]+)-[ \t]*\n[ \t]*([a-z]+)", repair, body)
            body = " ".join(body.split())
            prefix = identifier + ": "
            budget = leaf_size - len(tokenizer(prefix))
            if budget < 1:
                raise ValueError("Leaf size must allow room for the requirement identifier.")
            splitter = SentenceSplitter(chunk_size=budget, chunk_overlap=min(overlap, budget - 1))
            for part in splitter.split_text(body) or [""]:
                nodes.append(TextNode(text=(prefix + part).strip(), metadata=dict(doc.metadata)))
        if doc.text[start:].strip():
            section = Document(metadata=dict(doc.metadata), text=doc.text[start:])
            nodes.extend(get_leaf_nodes(parser.get_nodes_from_documents([section])))
    return nodes

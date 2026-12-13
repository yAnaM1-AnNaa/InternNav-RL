"""Build a private Chinese results book from the measured tables, charts and paired summaries."""
import argparse
from pathlib import Path

from . import checks, generation, paths, recorded
from .book import Book


def make(root):
    book = Book(root)
    paths.overview(book)
    paths.primary(book)
    checks.combined(book)
    paths.case(book)
    paths.stopping(book)
    paths.same_route(book)
    generation.primary(book)
    generation.partition(book)
    recorded.text(book)
    recorded.action(book)
    checks.recovery(book)
    recorded.expert_memory(book)
    paths.retrieval(book)
    recorded.correction(book)
    book.save(root/'exhibits/study.html', 'DualVLN 的指令拆分与导航',
              views=['learning', 'benchmark', 'segmenter', 'navigation'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    make(parser.parse_args().root)

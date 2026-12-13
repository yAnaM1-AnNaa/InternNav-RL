"""Build a private Chinese results book from the measured tables, charts and paired summaries."""
import argparse
from pathlib import Path

from . import generation, recorded
from .book import Book


def make(root):
    book = Book(root)
    generation.primary(book)
    recorded.text(book)
    recorded.action(book)
    recorded.expert_memory(book)
    recorded.correction(book)
    book.save(root/'exhibits/study_preview.html', 'DualVLN 阶段报告 · 训练、切分与专家录像',
              views=['learning', 'benchmark', 'segmenter'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    make(parser.parse_args().root)

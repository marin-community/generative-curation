# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""NeMo Curator's English heuristic filter cascade, as NVIDIA's Nemotron-CC tutorial configures it.

``FILTER_CHAIN`` is ``tutorials/nemotron-cc/config/heuristic_filter_en.yaml`` (NeMo Curator v0.9.0), in
order; the filter classes are NeMo Curator v0.4.1's ``nemo_curator.filters.heuristic_filter``, imported from
the package ``nemotron_runtime.assemble_nemo_curator`` builds (pure Python plus ``regex``). A document is
removed by the first filter whose ``keep_document`` is false, as in a ``ScoreFilter`` sequence.
"""

import importlib
import sys
from pathlib import Path

FILTER_CHAIN: list[tuple[str, dict]] = [
    ("NonAlphaNumericFilter", {"max_non_alpha_numeric_to_text_ratio": 0.25}),
    ("SymbolsToWordsFilter", {"max_symbol_to_word_ratio": 0.1}),
    ("NumbersFilter", {"max_number_to_text_ratio": 0.15}),
    ("UrlsFilter", {"max_url_to_text_ratio": 0.2}),
    ("WhiteSpaceFilter", {"max_white_space_ratio": 0.25}),
    ("ParenthesesFilter", {"max_parentheses_ratio": 0.1}),
    ("BoilerPlateStringFilter", {"remove_if_at_top_or_bottom": True, "max_boilerplate_string_ratio": 0.4}),
    ("RepeatedLinesFilter", {"max_repeated_line_fraction": 0.7}),
    ("RepeatedParagraphsFilter", {"max_repeated_paragraphs_ratio": 0.7}),
    ("RepeatedLinesByCharFilter", {"max_repeated_lines_char_ratio": 0.8}),
    ("RepeatedParagraphsByCharFilter", {"max_repeated_paragraphs_char_ratio": 0.8}),
    ("WordCountFilter", {"min_words": 50, "max_words": 100000}),
    ("PunctuationFilter", {"max_num_sentences_without_endmark_ratio": 0.85}),
    ("WordsWithoutAlphabetsFilter", {"min_words_with_alphabets": 0.8}),
    ("CommonEnglishWordsFilter", {"min_num_common_words": 2, "stop_at_false": True}),
    ("MeanWordLengthFilter", {"max_mean_word_length": 10, "min_mean_word_length": 3}),
    ("LongWordFilter", {"max_word_length": 1000}),
    ("EllipsisFilter", {"max_num_lines_ending_with_ellipsis_ratio": 0.3}),
    ("RepeatingTopNGramsFilter", {"n": 2, "max_repeating_ngram_ratio": 0.2}),
    ("RepeatingTopNGramsFilter", {"n": 3, "max_repeating_ngram_ratio": 0.18}),
    ("RepeatingTopNGramsFilter", {"n": 4, "max_repeating_ngram_ratio": 0.16}),
    ("RepeatingDuplicateNGramsFilter", {"n": 5, "max_repeating_duplicate_ngram_ratio": 0.15}),
    ("RepeatingDuplicateNGramsFilter", {"n": 6, "max_repeating_duplicate_ngram_ratio": 0.14}),
    ("RepeatingDuplicateNGramsFilter", {"n": 7, "max_repeating_duplicate_ngram_ratio": 0.13}),
    ("RepeatingDuplicateNGramsFilter", {"n": 8, "max_repeating_duplicate_ngram_ratio": 0.12}),
    ("RepeatingDuplicateNGramsFilter", {"n": 9, "max_repeating_duplicate_ngram_ratio": 0.11}),
    ("RepeatingDuplicateNGramsFilter", {"n": 10, "max_repeating_duplicate_ngram_ratio": 0.10}),
    ("BulletsFilter", {"max_bullet_lines_ratio": 0.9}),
]


class HeuristicCascade:
    def __init__(self, nemo_curator_root: Path) -> None:
        sys.path.insert(0, str(nemo_curator_root))
        module = importlib.import_module("nemo_curator.filters.heuristic_filter")
        self.filters = [
            (f"{name}" + (f"_{params['n']}" if "n" in params else ""), getattr(module, name)(**params))
            for name, params in FILTER_CHAIN
        ]

    def first_failure(self, text: str) -> str | None:
        """The name of the first filter that removes ``text``, or None when every filter keeps it."""
        for name, doc_filter in self.filters:
            if not doc_filter.keep_document(doc_filter.score_document(text)):
                return name
        return None

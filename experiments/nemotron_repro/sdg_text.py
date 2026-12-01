# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-CC's synthetic-data prompts, input segmentation, and output post-processing.

Prompts, task limits, and post-processing are NeMo Curator's Nemotron-CC implementation
(``nemo_curator/synthetic/prompts.py`` and ``nemotron_cc.py`` at v0.9.0, added 2025-02-12 in #527, and
``tutorials/nemotron-cc/nemotron_sdg_utilities.py``), restated here without Dask. The paper's chunk
limits (prompt included: Wikipedia 512, distill 2,000, extract knowledge 1,400, diverse QA and knowledge
list 1,000), sampling (top-p 0.9, temperature 0.5) and the < 50-token output filter all match it.

Segmentation deviates from the tutorial where the release says it must. Released diverse-QA records begin
with their exact source segment, so segmentation can be checked against them directly: on a CC-MAIN-2013-20
sample, the tutorial's rule (split on newlines, running count = line counts + 1 per join) reproduces
255/332 released segments, while stripping each line, dropping empty lines, and summing per-line counts
(``encode`` with its BOS, no join cost) reproduces 332/332. The per-task segment cap, the input limit
minus the HF-chat-formatted prompt minus 2, reproduces the release's maximum segment length (666 tokens for
diverse QA) exactly.
"""

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

NEMOTRON_CC_SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the questions."
)

NEMOTRON_CC_DISTILL_SYSTEM_PROMPT = (
    "You are an artificial intelligence assistant. You carefully provide accurate, factual, thoughtful, "
    "nuanced answers, and are brilliant at reasoning."
)

WIKIPEDIA_REPHRASING_PROMPT_TEMPLATE = """For the following paragraph give me a diverse paraphrase of the same in high quality English language as in sentences on Wikipedia. Begin your answer on a separate line with "Here is a paraphrased version:".

Text: {document}"""  # noqa: E501

DIVERSE_QA_PROMPT_TEMPLATE = """Task:
Read the text, ask questions and answer them.

Follow these instructions:
1. Ask diverse questions that require different cognitive skills or cover different aspects of the text.
2. Ask questions in various forms such as:
  - Yes/No questions that require determining whether a statement is true or false.
  - Open-ended questions that begin with words like what, how, when, where, why and who.
  - Multi-choice questions that offers two or more options to choose from. Include the options in the question.
  - Comparison questions that compare two quantities or objects and determine the relationship between them.
  - Reading comprehension questions that test the ability to understand and analyze the text.
  - Problem-solving questions that test the ability to solve mathematical, physical, or logical problems.
3. Focus on asking questions about factual information, important knowledge, or concrete details in the text.
4. Write questions and answers using clear and concise language.
5. Use plain text. Do not use Markdown.
6. Each question and answer pair should be on a separate line. Tag the question with "Question:" and the answer with "Answer:".

Text:
{document}

Task:
After reading the above text, ask up to 8 questions and provide the correct answers following the instructions. Give your response in this format:

Here are the questions and answers based on the provided text:
- Question: [first question] Answer: [first answer]
- Question: [second question] Answer: [second answer]
...."""  # noqa: E501

DISTILL_PROMPT_TEMPLATE = """Your task is to read and paraphrase the provided text following these instructions:
- Aim to create a condensed but accurate and informative version of the original text, not a simplistic summary.
- Capture and preserve the crucial information, key concepts, important values, factual details in the original text, while making it more readable and accessible.
- Retain technical terms, specialized vocabulary, and complex concepts.
- Retain examples, explanations of reasoning processes, and supporting evidence to maintain the text's depth and context.
- Only include information that is present in the original text. Do not adding new or unsubstantiated claims.
- Write the text in plain text without formatting.

Here is the text:
{document}

Task:
After thoroughly reading the above text, paraphrase it in high-quality and clear English following the instructions. Begin your response with "Paraphrased Text:"."""  # noqa: E501

EXTRACT_KNOWLEDGE_PROMPT_TEMPLATE = """Your task is to rewrite knowledge from the provided text following these instructions.
- Rewrite the text as a passage or passages using easy-to-understand and high-quality English like sentences in textbooks and Wikipedia.
- Focus on content in disciplines such as humanities, social sciences, natural sciences, technology, engineering, math, law and legal, business, management, art, education, agricultural sciences, politics, and history.
- Disregard content that does not contain useful facts or knowledge.
- Retain examples, explanations of reasoning processes, and supporting evidence to maintain the text's depth and context.
- Do not add or alter details. Only restate what is already in the text.
- Write in plain text.
- Do not add titles, subtitles, note, or comment.

Text:
{document}

Task:
Rewrite facts and knowledge from the above text as a passage or passages following the instructions."""  # noqa: E501

KNOWLEDGE_LIST_PROMPT_TEMPLATE = """Review the text and extract the key information. Follow these instructions:
- Carefully read the above text and provide a concise and organized list of factual information, concrete details, key concepts, and important numbers and statistics extracted from the text.
- Ensure each point is clear, specific, and supported by the original text.
- Ensure the extract text is information-dense and easier to learn from.
- Do not add titles or headings.

Text:
{document}

Task:
Extract the factual information, concrete details, and key concepts from the above text following the instructions."""  # noqa: E501

TOP_P = 0.9
TEMPERATURE = 0.5
DIVERSE_QA_PREFIX = "Here are the questions and answers based on the provided text:"
# NemotronCCDiverseQAPostprocessor's default; the tutorial never overrides it.
DIVERSE_QA_MAX_NUM_PAIRS = 1

MARKDOWN_BOLD_REGEX = r"\*\*(.*?)\*\*"
MARKDOWN_ITALIC_REGEX = r"\*(.*?)\*"
MARKDOWN_UNDERLINE_REGEX = r"_(.*?)_"
MARKDOWN_LINK_REGEX = r"\[.*?\]\((.*?)\)"


class Task(StrEnum):
    """Release ``kind2`` names: ``wrap_medium`` is the Wikipedia-style rephrasing."""

    WIKIPEDIA = "wrap_medium"
    DIVERSE_QA = "diverse_qa_pairs"
    DISTILL = "distill"
    EXTRACT_KNOWLEDGE = "extract_knowledge"
    KNOWLEDGE_LIST = "knowledge_list"


@dataclass(frozen=True)
class TaskConfig:
    system_prompt: str
    prompt_template: str
    min_document_tokens: int
    min_segment_tokens: int
    max_input_tokens: int
    max_output_tokens: int
    min_output_tokens: int


TASKS = {
    Task.WIKIPEDIA: TaskConfig(NEMOTRON_CC_SYSTEM_PROMPT, WIKIPEDIA_REPHRASING_PROMPT_TEMPLATE, 30, 10, 512, 512, 50),
    Task.DIVERSE_QA: TaskConfig(NEMOTRON_CC_SYSTEM_PROMPT, DIVERSE_QA_PROMPT_TEMPLATE, 30, 30, 1000, 600, 100),
    Task.DISTILL: TaskConfig(NEMOTRON_CC_DISTILL_SYSTEM_PROMPT, DISTILL_PROMPT_TEMPLATE, 30, 10, 2000, 1600, 50),
    Task.EXTRACT_KNOWLEDGE: TaskConfig(
        NEMOTRON_CC_SYSTEM_PROMPT, EXTRACT_KNOWLEDGE_PROMPT_TEMPLATE, 30, 30, 1400, 1400, 50
    ),
    Task.KNOWLEDGE_LIST: TaskConfig(NEMOTRON_CC_SYSTEM_PROMPT, KNOWLEDGE_LIST_PROMPT_TEMPLATE, 30, 30, 1000, 600, 50),
}
HIGH_QUALITY_TASKS = (Task.WIKIPEDIA, Task.DIVERSE_QA, Task.DISTILL, Task.EXTRACT_KNOWLEDGE, Task.KNOWLEDGE_LIST)
LOW_QUALITY_TASKS = (Task.WIKIPEDIA,)


class Tokenizer:
    """The generator's HF tokenizer: ``count`` is NeMo Curator's ``TokenCountFilter`` (``len(encode(text))``,
    BOS included) and ``prompt_ids`` its chat formatting."""

    def __init__(self, hf_tokenizer) -> None:
        self.hf = hf_tokenizer

    def count(self, text: str) -> int:
        return len(self.hf.encode(text))

    def counts(self, texts: list[str]) -> list[int]:
        """``count`` of each text, in one batched call."""
        return [len(ids) for ids in self.hf(texts)["input_ids"]] if texts else []

    def chat_ids(self, system_prompt: str, user_prompt: str) -> list[int]:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        # The template writes the BOS token itself.
        return self.hf.encode(self.hf.apply_chat_template(messages, tokenize=False), add_special_tokens=False)


def max_segment_tokens(tokenizer: Tokenizer, config: TaskConfig) -> int:
    """``build_preprocessing_pipeline``: the input limit minus the chat-formatted prompt, minus 2."""
    prefix = len(tokenizer.chat_ids(config.system_prompt, config.prompt_template.format(document="placeholder")))
    return config.max_input_tokens - prefix - 2


def counted_lines(text: str, tokenizer: Tokenizer) -> tuple[int, list[tuple[str, int]]]:
    """A document's token count and its stripped, non-empty lines with their token counts (task-independent)."""
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    document_tokens, *line_tokens = tokenizer.counts([text, *lines])
    return document_tokens, list(zip(lines, line_tokens, strict=True))


def join_segments(document_tokens: int, counted: list[tuple[str, int]], config: TaskConfig, limit: int) -> list[str]:
    """``segments`` from a document's ``counted_lines``."""
    if document_tokens < config.min_document_tokens:
        return []
    joined: list[tuple[str, int]] = []
    for line, n in counted:
        if n > limit:
            continue
        if joined and joined[-1][1] + n <= limit:
            joined[-1] = (joined[-1][0] + "\n" + line, joined[-1][1] + n)
        else:
            joined.append((line, n))
    return [segment for segment, n in joined if n >= config.min_segment_tokens]


def segments(text: str, tokenizer: Tokenizer, config: TaskConfig, limit: int) -> list[str]:
    """One document's generator inputs, as the release shows they were built (see module docstring).

    Documents under ``min_document_tokens`` are skipped; lines are stripped and empty ones dropped;
    lines over ``limit`` tokens are discarded; adjacent lines are greedily joined with newlines while
    the sum of their token counts stays within ``limit``; joined segments under ``min_segment_tokens``
    are dropped.
    """
    return join_segments(*counted_lines(text, tokenizer), config, limit)


def remove_markdown(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        line = re.sub(MARKDOWN_BOLD_REGEX, r"\1", line)
        line = re.sub(MARKDOWN_ITALIC_REGEX, r"\1", line)
        line = re.sub(MARKDOWN_UNDERLINE_REGEX, r"\1", line)
        line = re.sub(MARKDOWN_LINK_REGEX, r"\1", line)
        lines.append(line)
    return "\n".join(lines)


def remove_quotation(text: str) -> str:
    if len(text.strip()) > 2 and text[0] == '"' and text[-1] == '"':
        if "\n" not in text.strip() or text.split("\n")[0][-1] != '"':
            text = text[1:-1]
    return text


def slice_after(text: str, left: str) -> str:
    """``Slicer(left=..., include_left=False, strip=True)``."""
    found = text.find(left)
    if found == -1:
        return ""
    return text[found + len(left) :].strip()


def remove_lines(text: str, patterns: list[str]) -> str:
    return "\n".join(line for line in text.split("\n") if line not in patterns)


def diverse_qa(segment: str, response: str, tokenizer: Tokenizer, rng: random.Random) -> str:
    """``NemotronCCDiverseQAPostprocessor``: shuffle the QA pairs, keep 1..max(1, segment tokens / 150),
    append them to the segment."""
    lines = [line.strip() for line in response.split("\n") if line.strip()]
    if not lines:
        return ""
    lines = [line[2:].strip() if line.startswith("- ") else line for line in lines]
    if lines[0] == DIVERSE_QA_PREFIX:
        lines = lines[1:]
    pairs: list[str] = []
    for line in lines:
        if line.startswith("Question:"):
            pairs.append(line)
        elif pairs:
            pairs[-1] += "\n" + line
        else:
            return ""
    if not pairs:
        return ""
    rng.shuffle(pairs)
    num_tokens = len(tokenizer.hf.tokenize(segment))
    pairs = pairs[: rng.randint(1, max(1, int(DIVERSE_QA_MAX_NUM_PAIRS * num_tokens / 150)))]
    return f"{segment}\n\n" + "\n\n".join(pairs)


def knowledge_list(text: str) -> str:
    """``NemotronCCKnowledgeListPostprocessor``."""
    lines = []
    for index, line in enumerate(text.split("\n")):
        if index == 0 and not line.startswith("-"):
            continue
        lines.append(line[2:].strip() if line.startswith(("  ", "- ")) else line)
    return "\n".join(lines)


def postprocess(
    task: Task, segment: str, response: str, tokenizer: Tokenizer, rng: random.Random
) -> tuple[str | None, str]:
    """One generator response through the task's post-processing: (text, "ok") or (None, reason).

    The Wikipedia task's per-document join and minimum length are applied later by ``join_wikipedia``.
    """
    config = TASKS[task]
    if tokenizer.count(response) > config.max_output_tokens - 2:
        return None, "over_length"
    text = remove_markdown(response)
    steps: dict[Task, Callable[[str], str]] = {
        Task.WIKIPEDIA: lambda t: (
            remove_quotation(slice_after(t, "Here is a paraphrased version:"))
            if t.startswith("Here is a paraphrased version:")
            else ""
        ),
        Task.DISTILL: lambda t: (
            remove_quotation(slice_after(t, "Paraphrased Text:")) if t.startswith("Paraphrased Text:") else ""
        ),
        Task.EXTRACT_KNOWLEDGE: lambda t: remove_lines(t, ["Passage:", "Passage 1:", "Passage 2:", "Passage 3:"]),
        Task.KNOWLEDGE_LIST: knowledge_list,
        Task.DIVERSE_QA: lambda t: diverse_qa(segment, t, tokenizer, rng),
    }
    text = steps[task](text)
    if not text:
        return None, "format"
    if task == Task.WIKIPEDIA:
        return text, "ok"
    if tokenizer.count(text) < config.min_output_tokens:
        return None, "under_length"
    return text, "ok"


def join_wikipedia(texts: list[str], tokenizer: Tokenizer) -> str | None:
    """A document's rephrased segments, joined with newlines and dropped under 50 tokens."""
    if not texts:
        return None
    joined = "\n".join(texts)
    return joined if tokenizer.count(joined) >= TASKS[Task.WIKIPEDIA].min_output_tokens else None

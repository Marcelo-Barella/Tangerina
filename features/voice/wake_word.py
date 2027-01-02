import re
import unicodedata
from typing import List, Optional, Tuple

WAKE_WORD = "tangerina"
WAKE_WORD_KEY = "tanjerina"
STRICT_MAX_DISTANCE = 1
LOOSE_MAX_DISTANCE = 2
MIN_KEY_LENGTH = 7
MAX_KEY_LENGTH = 11
MAX_SPLIT_WORDS = 3
MIN_SPLIT_PART_LENGTH = 2

LOOSE_ALIASES = frozenset({"angelina", "anjelina", "angelino", "angerina", "anjerina"})
GREETINGS = frozenset({"oi", "oie", "ola", "ei", "hey", "hei", "eai", "e ai", "iai", "i ai", "alo", "fala", "salve"})
MAX_GREETING_WORDS = 2

_WORD_RE = re.compile(r"[\w\u0300-\u036f]+")
_SPLIT_GAP_RE = re.compile(r"[\s-]+")
_LEADING_SEPARATORS_RE = re.compile(r"^\W+")
_LOOSE_SHAPE_RE = re.compile(r"(?:[ei]?t[aei]n|tem|an[gj])[a-z]*rin[ae]")

_PHONETIC_RULES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"y"), "i"),
    (re.compile(r"g(?=[ei])"), "j"),
    (re.compile(r"ch|sh|x"), "j"),
    (re.compile(r"m"), "n"),
    (re.compile(r"d"), "t"),
    (re.compile(r"(.)\1+"), r"\1"),
    (re.compile(r"^[aei](?=t)"), ""),
)


def _normalize(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _phonetic_key(word: str) -> str:
    for pattern, replacement in _PHONETIC_RULES:
        word = pattern.sub(replacement, word)
    return word


_LOOSE_ALIAS_KEYS = tuple({_phonetic_key(alias) for alias in LOOSE_ALIASES})


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, 1):
        current = [row]
        for column, right_char in enumerate(right, 1):
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def _match_distance(word: str, near_start: bool) -> Optional[int]:
    if near_start and word in LOOSE_ALIASES:
        return LOOSE_MAX_DISTANCE
    if not MIN_KEY_LENGTH <= len(word) <= MAX_KEY_LENGTH + 2:
        return None
    key = _phonetic_key(word)
    if not MIN_KEY_LENGTH <= len(key) <= MAX_KEY_LENGTH:
        return None
    distance = _edit_distance(key, WAKE_WORD_KEY)
    if distance <= STRICT_MAX_DISTANCE and key.startswith("t"):
        prefixed_alias = key != WAKE_WORD_KEY and key.endswith(_LOOSE_ALIAS_KEYS)
        return None if prefixed_alias and not near_start else distance
    if near_start and distance <= LOOSE_MAX_DISTANCE and _LOOSE_SHAPE_RE.fullmatch(word):
        return distance
    return None


def _joinable(text: str, tokens: List[re.Match], words: List[str], start: int, size: int) -> bool:
    end = start + size
    if end > len(tokens):
        return False
    if any(len(word) < MIN_SPLIT_PART_LENGTH for word in words[start:end]):
        return False
    return all(
        _SPLIT_GAP_RE.fullmatch(text[tokens[index].end():tokens[index + 1].start()])
        for index in range(start, end - 1)
    )


def _match_end(text: str, tokens: List[re.Match], words: List[str], start: int, near_start: bool) -> Optional[int]:
    best: Optional[Tuple[int, int]] = None
    for size in range(1, MAX_SPLIT_WORDS + 1):
        if size > 1 and not _joinable(text, tokens, words, start, size):
            break
        distance = _match_distance("".join(words[start:start + size]), near_start)
        if distance is not None and (best is None or distance < best[0]):
            best = (distance, tokens[start + size - 1].end())
    return best[1] if best else None


def _exact_match_end(token: re.Match, word: str) -> int:
    normalized_end = word.index(WAKE_WORD) + len(WAKE_WORD)
    raw = token.group()
    offset = 0
    while len(_normalize(raw[:offset])) < normalized_end:
        offset += 1
    while offset < len(raw) and unicodedata.combining(raw[offset]):
        offset += 1
    return token.start() + offset


def _is_near_start(words: List[str], index: int) -> bool:
    return index == 0 or (index <= MAX_GREETING_WORDS and " ".join(words[:index]) in GREETINGS)


def command_after_wake_word(text: str) -> Optional[str]:
    tokens = list(_WORD_RE.finditer(text))
    words = [_normalize(token.group()) for token in tokens]
    for token, word in zip(tokens, words):
        if WAKE_WORD in word:
            return _LEADING_SEPARATORS_RE.sub("", text[_exact_match_end(token, word):]).strip()
    for index in range(len(tokens)):
        near_start = _is_near_start(words, index)
        end = _match_end(text, tokens, words, index, near_start)
        if end is not None:
            return _LEADING_SEPARATORS_RE.sub("", text[end:]).strip()
    return None

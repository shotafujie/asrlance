"""Cohere Transcribe 2 の単語登録（語彙バイアス）実験用の純粋関数。

- insert_context: デコーダの <|startofcontext|> 区間に語彙を差し込む（方式A）
- build_variants / boost_ids: 登録語のトークン列を前方一致で追い、次に来るべきトークンへ加点する（方式B）
"""
from typing import Callable, Iterable, List, Sequence, Set

CONTEXT_START = "<|startofcontext|>"
_JOINER = "の"  # 文中（▁なし）の分割を得るための前置き


def insert_context(prompt: str, context: str) -> str:
    assert prompt.startswith(CONTEXT_START), prompt
    return CONTEXT_START + context + prompt[len(CONTEXT_START):]


def build_variants(
    tokenize: Callable[[str], List[int]], words: Iterable[str], drop_leading: Set[int] = frozenset()
) -> List[List[int]]:
    """各語の「文頭形」と「文中形」のトークン列を重複なしで返す。

    drop_leading: 先頭に単独で付く語境界トークン（"▁"）。毎ステップ加点されて暴走するので除く。
    """
    joiner = tokenize(_JOINER)
    variants: List[List[int]] = []
    for word in words:
        forms = [tokenize(word)]
        joined = tokenize(_JOINER + word)
        if joined[: len(joiner)] == joiner and len(joined) > len(joiner):
            forms.append(joined[len(joiner):])
        for form in forms:
            while form and form[0] in drop_leading:
                form = form[1:]
            if form and form not in variants:
                variants.append(form)
    return variants


def boost_ids(history: Sequence[int], variants: Sequence[Sequence[int]]) -> Set[int]:
    """次のステップで加点するトークン id の集合。

    語の先頭トークンは常に候補。途中まで一致している語は次のトークンを候補にする。
    """
    result: Set[int] = set()
    for seq in variants:
        result.add(seq[0])
        for k in range(1, len(seq)):
            if len(history) >= k and list(history[-k:]) == list(seq[:k]):
                result.add(seq[k])
    return result

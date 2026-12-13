"""Shared tokenisation used by BM25, the lexical reranker and the hashing embedder."""
import re

STOPWORDS = frozenset("""
a an and are as at be but by can do does for from has have how i if in into is it its
may must of on or our shall should so such than that the their them then there these
this to under was we what when where which while who whom why will with within would you your
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_stem(t) for t in tokens]


def _stem(token: str) -> str:
    """Very light suffix stripping so 'customers'/'customer' and 'verified'/'verify' match."""
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""),
                         ("s", "")):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)] + repl
    return token

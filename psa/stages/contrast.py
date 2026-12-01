"""Explicit contrast cues between two sentences (correction plan Phase 3, M3). No model.

NLI (deberta-v3-small) reads intensity or wording changes ("often" -> "always", "released"
-> "cancelled", an added "with no sensor on the ground") as contradictions. A contradiction
is only accepted when the two sentences also show an EXPLICIT contrast:

- ``negation``  a negation (not, no, never, without, nobody, n't, ...) in a piece of one
                sentence that shares a content word with the other sentence, with no such
                negated piece on the other side. A negation inside an added detail that
                shares nothing ("..., with no gauge in the river") is not a contrast.
- ``antonym``   an opposite pair, one word in each sentence (rose/fell, open/closed,
                increase/reduce, free/pay, allow/ban, online/offline, ...), and neither
                sentence contains both words. The lexicon is general English, written once.
- ``number``    a piece of each sentence holds numbers (digits or number words, "ten" =
                "10"), the two pieces share a content word, and the number sets differ.

The cue is a NECESSARY condition only: NLI must still find the contradiction.
"""

from __future__ import annotations

import re

from psa.stages.compare import content_words

_NEG = {"not", "no", "never", "without", "nobody", "none", "nothing", "neither", "nor",
        "nowhere", "cannot", "noone"}
_NEG_SUFFIX = "n't"
_PIECE_CUT = re.compile(r"[,;:()]|\s[-–—]\s|\b(?:and|but|so|while|whereas|because|although)\b",
                        re.I)

# Opposite pairs, general English. Each side lists base forms; inflections are generated.
_ANTONYMS: list[tuple[set[str], set[str]]] = [
    ({"increase", "rise", "grow", "raise", "climb", "go up", "up", "boost"},
     {"decrease", "reduce", "fall", "drop", "decline", "cut", "lower", "shrink", "go down", "down"}),
    ({"more", "higher", "greater", "most", "many", "much"}, {"less", "fewer", "lower", "least", "few", "little"}),
    ({"less", "too little"}, {"enough", "sufficient", "plenty"}),
    ({"open"}, {"close", "closed", "shut"}),
    ({"allow", "permit"}, {"ban", "forbid", "prohibit", "block"}),
    ({"accept", "agree", "approve", "support"}, {"reject", "refuse", "disagree", "oppose", "deny"}),
    ({"free"}, {"pay", "paid", "charge", "expensive"}),
    ({"cheap", "inexpensive"}, {"expensive", "costly"}),
    ({"safe"}, {"unsafe", "dangerous", "risky", "harmful"}),
    ({"easy", "simple"}, {"hard", "difficult", "complicated"}),
    ({"online", "connected"}, {"offline", "disconnected"}),
    ({"possible"}, {"impossible"}),
    ({"include"}, {"exclude"}),
    ({"win", "gain"}, {"lose", "loss"}),
    ({"succeed", "success", "successful"}, {"fail", "failure", "unsuccessful"}),
    ({"start", "begin", "launch"}, {"stop", "end", "finish", "cancel"}),
    ({"early", "on time", "punctual"}, {"late", "delayed"}),
    ({"fast", "quick", "quickly", "rapid"}, {"slow", "slowly"}),
    ({"big", "large", "huge"}, {"small", "tiny", "little"}),
    ({"long"}, {"short"}),
    ({"old", "older"}, {"new", "newer", "young", "younger"}),
    ({"hot", "warm"}, {"cold", "cool"}),
    ({"strong", "stronger"}, {"weak", "weaker"}),
    ({"good", "better", "best"}, {"bad", "worse", "worst"}),
    ({"improve"}, {"worsen", "harm", "damage", "hurt"}),
    ({"help"}, {"harm", "hurt"}),
    ({"always", "all", "every", "everyone", "everything", "everybody"},
     {"never", "none", "nobody", "nothing", "noone"}),
    ({"mandatory", "compulsory", "required", "obligatory"}, {"optional", "voluntary"}),
    ({"public"}, {"private"}),
    ({"present"}, {"absent", "missing"}),
    ({"true", "correct"}, {"false", "wrong", "incorrect"}),
    ({"same", "similar"}, {"different"}),
    ({"love", "enjoy"}, {"dislike", "hate"}),
    ({"full", "crowded", "busy"}, {"empty", "quiet"}),
    ({"remember"}, {"forget"}),
    ({"add"}, {"remove", "delete"}),
    ({"buy"}, {"sell"}),
    ({"arrive", "enter"}, {"leave", "exit"}),
    ({"before"}, {"after"}),
    ({"inside", "indoor", "indoors"}, {"outside", "outdoor", "outdoors"}),
    ({"positive"}, {"negative"}),
    ({"rich"}, {"poor"}),
    ({"healthy"}, {"unhealthy", "sick", "ill"}),
    ({"legal"}, {"illegal"}),
]
_IRREGULAR = {"rose": "rise", "risen": "rise", "fell": "fall", "fallen": "fall", "grew": "grow",
              "grown": "grow", "lost": "lose", "won": "win", "began": "begin", "begun": "begin",
              "left": "leave", "bought": "buy", "sold": "sell", "forgot": "forget",
              "forgotten": "forget", "paid": "pay", "closed": "close", "less": "less",
              "always": "always", "news": "news"}

_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUM_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
                   "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
                   "million": 1_000_000, "billion": 1_000_000_000, "half": 0.5, "quarter": 0.25,
                   "dozen": 12})


def _lemma(w: str) -> str:
    """Crude shared stem: irregular forms mapped, one suffix cut, trailing 'e' dropped, so
    close/closed/closes, increase/increased/increasing, rise/rose/rises meet."""
    w = _IRREGULAR.get(w.lower(), w.lower())
    for suf, rep in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[: -len(suf)] + rep
            if suf in ("ing", "ed") and len(w) > 2 and w[-1] == w[-2] and w[-1] not in "ls":
                w = w[:-1]                             # dropped -> dropp -> drop
            break
    return w.rstrip("e") or w


def _lemmas(text: str) -> list[str]:
    return [_lemma(t) for t in re.findall(r"[a-z]+", text.lower())]


def _has_term(lem: list[str], raw: str, term: str) -> bool:
    if " " in term:
        return re.search(r"\b" + re.escape(term) + r"\b", raw) is not None
    return _lemma(term) in lem


_LEXICON = [(sorted(a), sorted(b)) for a, b in _ANTONYMS]


def antonym_cue(a: str, b: str) -> str | None:
    ra, rb = a.lower(), b.lower()
    la, lb = _lemmas(a), _lemmas(b)
    for left, right in _LEXICON:
        for x in left:
            for y in right:
                if x == y:
                    continue
                for (l1, r1, l2, r2) in ((la, ra, lb, rb), (lb, rb, la, ra)):
                    if (_has_term(l1, r1, x) and _has_term(l2, r2, y)
                            and not _has_term(l1, r1, y) and not _has_term(l2, r2, x)):
                        return f"{x}/{y}"
    return None


def _negated(piece: str) -> bool:
    toks = re.findall(r"[a-z']+", piece.lower())
    return any(t in _NEG or t.endswith(_NEG_SUFFIX) for t in toks)


def _stems(text: str) -> set[str]:
    return {_lemma(w) for w in content_words(text)} - _NEG


def _relevant_negation(x: str, y: str) -> bool:
    """A negated piece of x that shares a content word with y."""
    other = _stems(y)
    return any(_negated(p) and (_stems(p) & other) for p in _PIECE_CUT.split(x) if p and p.strip())


def negation_cue(a: str, b: str) -> bool:
    return _relevant_negation(a, b) != _relevant_negation(b, a)


def numbers(text: str) -> set[float]:
    out = {float(n.replace(",", "")) for n in re.findall(r"\d+(?:[.,]\d+)?", text)
           if n.replace(",", "").replace(".", "", 1).isdigit()}
    out |= {float(_NUM_WORDS[w]) for w in re.findall(r"[a-z]+", text.lower()) if w in _NUM_WORDS}
    return out


def _number_pieces(text: str) -> list[tuple[set[float], set[str]]]:
    out = []
    for p in _PIECE_CUT.split(text):
        if p and p.strip() and numbers(p):
            out.append((numbers(p), _stems(p) - set(_NUM_WORDS)))
    return out


def number_cue(a: str, b: str) -> bool:
    """Different numbers for the same thing: a piece with numbers on each side, sharing a
    content word, with different number sets ("ten thousand products" vs "a quarter of the
    waste" share nothing and are not a contrast)."""
    for na, wa in _number_pieces(a):
        for nb, wb in _number_pieces(b):
            if wa & wb and na != nb:
                return True
    return False


def contrast_cues(a: str, b: str) -> list[str]:
    """Explicit contrasts between a and b (empty list = none)."""
    out = []
    if negation_cue(a, b):
        out.append("negation")
    ant = antonym_cue(a, b)
    if ant:
        out.append(f"antonym:{ant}")
    if number_cue(a, b):
        out.append("number")
    return out

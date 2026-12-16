"""Rule-based English grapheme-to-phoneme conversion.

Two layers: an exceptions dictionary for high-frequency words whose spelling
is irregular, then an ordered context rule scanner. Output is a list of
ARPABET-style phoneme strings plus a stressed-vowel index. For anything the
rules mangle, users can pass phonemes directly with square brackets:
    voice.speak("[HH AH L OW  W ER L D]")
"""

from __future__ import annotations

EXCEPTIONS = {
    "the": ["DH", "AX"], "a": ["AX"], "an": ["AE", "N"], "of": ["AH", "V"],
    "to": ["T", "UW"], "and": ["AE", "N", "D"], "is": ["IH", "Z"],
    "was": ["W", "AH", "Z"], "are": ["AA", "R"], "you": ["Y", "UW"],
    "your": ["Y", "AO", "R"], "i": ["AY"], "he": ["HH", "IY"], "she": ["SH", "IY"],
    "we": ["W", "IY"], "they": ["DH", "EY"], "what": ["W", "AH", "T"],
    "when": ["W", "EH", "N"], "where": ["W", "EH", "R"], "why": ["W", "AY"],
    "who": ["HH", "UW"], "how": ["HH", "AW"], "hello": ["HH", "AX", "L", "OW"],
    "hi": ["HH", "AY"], "world": ["W", "ER", "L", "D"], "voice": ["V", "OY", "S"],
    "one": ["W", "AH", "N"], "two": ["T", "UW"], "once": ["W", "AH", "N", "S"],
    "do": ["D", "UW"], "does": ["D", "AH", "Z"], "done": ["D", "AH", "N"],
    "go": ["G", "OW"], "going": ["G", "OW", "IH", "NG"], "gone": ["G", "AO", "N"],
    "have": ["HH", "AE", "V"], "has": ["HH", "AE", "Z"], "had": ["HH", "AE", "D"],
    "be": ["B", "IY"], "been": ["B", "IH", "N"], "being": ["B", "IY", "IH", "NG"],
    "am": ["AE", "M"], "my": ["M", "AY"], "me": ["M", "IY"], "mine": ["M", "AY", "N"],
    "said": ["S", "EH", "D"], "says": ["S", "EH", "Z"], "say": ["S", "EY"],
    "come": ["K", "AH", "M"], "some": ["S", "AH", "M"], "love": ["L", "AH", "V"],
    "live": ["L", "IH", "V"], "give": ["G", "IH", "V"], "take": ["T", "EY", "K"],
    "make": ["M", "EY", "K"], "made": ["M", "EY", "D"], "time": ["T", "AY", "M"],
    "like": ["L", "AY", "K"], "just": ["JH", "AH", "S", "T"], "know": ["N", "OW"],
    "knew": ["N", "UW"], "knows": ["N", "OW", "Z"], "think": ["TH", "IH", "NG", "K"],
    "thought": ["TH", "AO", "T"], "would": ["W", "UH", "D"], "could": ["K", "UH", "D"],
    "should": ["SH", "UH", "D"], "right": ["R", "AY", "T"], "night": ["N", "AY", "T"],
    "light": ["L", "AY", "T"], "might": ["M", "AY", "T"], "sight": ["S", "AY", "T"],
    "eight": ["EY", "T"], "weight": ["W", "EY", "T"], "people": ["P", "IY", "P", "AX", "L"],
    "because": ["B", "IH", "K", "AO", "Z"], "through": ["TH", "R", "UW"],
    "though": ["DH", "OW"], "laugh": ["L", "AE", "F"], "enough": ["IH", "N", "AH", "F"],
    "tough": ["T", "AH", "F"], "rough": ["R", "AH", "F"], "cough": ["K", "AO", "F"],
    "eye": ["AY"], "eyes": ["AY", "Z"], "their": ["DH", "EH", "R"],
    "there": ["DH", "EH", "R"], "these": ["DH", "IY", "Z"], "those": ["DH", "OW", "Z"],
    "than": ["DH", "AE", "N"], "then": ["DH", "EH", "N"], "them": ["DH", "EH", "M"],
    "this": ["DH", "IH", "S"], "that": ["DH", "AE", "T"], "with": ["W", "IH", "DH"],
    "will": ["W", "IH", "L"], "can": ["K", "AE", "N"], "about": ["AX", "B", "AW", "T"],
    "out": ["AW", "T"], "our": ["AW", "R"], "hour": ["AW", "R"], "here": ["HH", "IY", "R"],
    "hear": ["HH", "IY", "R"], "near": ["N", "IY", "R"], "year": ["Y", "IY", "R"],
    "years": ["Y", "IY", "R", "Z"], "very": ["V", "EH", "R", "IY"],
    "every": ["EH", "V", "R", "IY"], "only": ["OW", "N", "L", "IY"],
    "other": ["AH", "DH", "ER"], "another": ["AX", "N", "AH", "DH", "ER"],
    "mother": ["M", "AH", "DH", "ER"], "father": ["F", "AA", "DH", "ER"],
    "brother": ["B", "R", "AH", "DH", "ER"], "water": ["W", "AO", "T", "ER"],
    "over": ["OW", "V", "ER"], "under": ["AH", "N", "D", "ER"],
    "after": ["AE", "F", "T", "ER"], "again": ["AX", "G", "EH", "N"],
    "against": ["AX", "G", "EH", "N", "S", "T"], "away": ["AX", "W", "EY"],
    "always": ["AO", "L", "W", "EY", "Z"], "also": ["AO", "L", "S", "OW"],
    "almost": ["AO", "L", "M", "OW", "S", "T"], "around": ["ER", "AW", "N", "D"],
    "before": ["B", "IH", "F", "AO", "R"], "begin": ["B", "IH", "G", "IH", "N"],
    "between": ["B", "IH", "T", "W", "IY", "N"], "both": ["B", "OW", "TH"],
    "call": ["K", "AO", "L"], "came": ["K", "EY", "M"], "children": ["CH", "IH", "L", "D", "R", "AH", "N"],
    "city": ["S", "IH", "T", "IY"], "close": ["K", "L", "OW", "Z"],
    "down": ["D", "AW", "N"], "each": ["IY", "CH"], "even": ["IY", "V", "AX", "N"],
    "face": ["F", "EY", "S"], "few": ["F", "Y", "UW"], "find": ["F", "AY", "N", "D"],
    "first": ["F", "ER", "S", "T"], "found": ["F", "AW", "N", "D"], "four": ["F", "AO", "R"],
    "from": ["F", "R", "AH", "M"], "get": ["G", "EH", "T"], "girl": ["G", "ER", "L"],
    "good": ["G", "UH", "D"], "great": ["G", "R", "EY", "T"], "hand": ["HH", "AE", "N", "D"],
    "head": ["HH", "EH", "D"], "help": ["HH", "EH", "L", "P"], "her": ["HH", "ER"],
    "high": ["HH", "AY"], "him": ["HH", "IH", "M"], "his": ["HH", "IH", "Z"],
    "home": ["HH", "OW", "M"], "house": ["HH", "AW", "S"], "into": ["IH", "N", "T", "UW"],
    "keep": ["K", "IY", "P"], "kind": ["K", "AY", "N", "D"], "last": ["L", "AE", "S", "T"],
    "late": ["L", "EY", "T"], "learn": ["L", "ER", "N"], "leave": ["L", "IY", "V"],
    "left": ["L", "EH", "F", "T"], "life": ["L", "AY", "F"], "little": ["L", "IH", "T", "AX", "L"],
    "long": ["L", "AO", "NG"], "look": ["L", "UH", "K"], "man": ["M", "AE", "N"],
    "many": ["M", "EH", "N", "IY"], "may": ["M", "EY"], "mean": ["M", "IY", "N"],
    "men": ["M", "EH", "N"], "mind": ["M", "AY", "N", "D"], "money": ["M", "AH", "N", "IY"],
    "more": ["M", "AO", "R"], "most": ["M", "OW", "S", "T"], "move": ["M", "UW", "V"],
    "much": ["M", "AH", "CH"], "must": ["M", "AH", "S", "T"], "name": ["N", "EY", "M"],
    "need": ["N", "IY", "D"], "never": ["N", "EH", "V", "ER"], "new": ["N", "UW"],
    "news": ["N", "UW", "Z"], "next": ["N", "EH", "K", "S", "T"], "no": ["N", "OW"],
    "not": ["N", "AA", "T"], "now": ["N", "AW"], "number": ["N", "AH", "M", "B", "ER"],
    "off": ["AO", "F"], "often": ["AO", "F", "AX", "N"], "old": ["OW", "L", "D"],
    "on": ["AA", "N"], "open": ["OW", "P", "AX", "N"], "or": ["AO", "R"],
    "order": ["AO", "R", "D", "ER"], "own": ["OW", "N"], "part": ["P", "AA", "R", "T"],
    "place": ["P", "L", "EY", "S"], "play": ["P", "L", "EY"], "put": ["P", "UH", "T"],
    "read": ["R", "IY", "D"], "really": ["R", "IY", "L", "IY"], "school": ["S", "K", "UW", "L"],
    "see": ["S", "IY"], "seem": ["S", "IY", "M"], "seen": ["S", "IY", "N"],
    "several": ["S", "EH", "V", "R", "AX", "L"], "show": ["SH", "OW"], "side": ["S", "AY", "D"],
    "since": ["S", "IH", "N", "S"], "small": ["S", "M", "AO", "L"], "so": ["S", "OW"],
    "sorry": ["S", "AA", "R", "IY"], "start": ["S", "T", "AA", "R", "T"],
    "still": ["S", "T", "IH", "L"], "story": ["S", "T", "AO", "R", "IY"],
    "such": ["S", "AH", "CH"], "sure": ["SH", "UH", "R"], "talk": ["T", "AO", "K"],
    "tell": ["T", "EH", "L"], "than1": [], "thing": ["TH", "IH", "NG"],
    "things": ["TH", "IH", "NG", "Z"], "three": ["TH", "R", "IY"],
    "today": ["T", "AX", "D", "EY"], "together": ["T", "AX", "G", "EH", "DH", "ER"],
    "told": ["T", "OW", "L", "D"], "too": ["T", "UW"], "took": ["T", "UH", "K"],
    "turn": ["T", "ER", "N"], "until": ["AX", "N", "T", "IH", "L"], "upon": ["AX", "P", "AA", "N"],
    "us": ["AH", "S"], "use": ["Y", "UW", "Z"], "used": ["Y", "UW", "Z", "D"],
    "walk": ["W", "AO", "K"], "want": ["W", "AA", "N", "T"], "war": ["W", "AO", "R"],
    "warm": ["W", "AO", "R", "M"], "way": ["W", "EY"], "week": ["W", "IY", "K"],
    "well": ["W", "EH", "L"], "went": ["W", "EH", "N", "T"], "were": ["W", "ER"],
    "white": ["W", "AY", "T"], "whole": ["HH", "OW", "L"], "wide": ["W", "AY", "D"],
    "wife": ["W", "AY", "F"], "woman": ["W", "UH", "M", "AX", "N"],
    "women": ["W", "IH", "M", "IH", "N"], "word": ["W", "ER", "D"],
    "words": ["W", "ER", "D", "Z"], "work": ["W", "ER", "K"], "working": ["W", "ER", "K", "IH", "NG"],
    "write": ["R", "AY", "T"], "wrong": ["R", "AO", "NG"], "yeah": ["Y", "EH", "AE"],
    "yes": ["Y", "EH", "S"], "yet": ["Y", "EH", "T"], "young": ["Y", "AH", "NG"],
    "don't": ["D", "OW", "N", "T"], "can't": ["K", "AE", "N", "T"],
    "won't": ["W", "OW", "N", "T"], "it's": ["IH", "T", "S"],
    "i'm": ["AY", "M"], "i've": ["AY", "V"], "i'll": ["AY", "L"],
    "agent": ["EY", "JH", "AX", "N", "T"], "robot": ["R", "OW", "B", "AA", "T"],
    "computer": ["K", "AX", "M", "P", "Y", "UW", "T", "ER"],
    "machine": ["M", "AX", "SH", "IY", "N"], "human": ["HH", "Y", "UW", "M", "AX", "N"],
    "creative": ["K", "R", "IY", "EY", "T", "IH", "V"],
    "realistic": ["R", "IY", "AX", "L", "IH", "S", "T", "IH", "K"],
    "vocal": ["V", "OW", "K", "AX", "L"], "folds": ["F", "OW", "L", "D", "Z"],
    "amazing": ["AX", "M", "EY", "Z", "IH", "NG"],
    "awesome": ["AO", "S", "AX", "M"], "beautiful": ["B", "Y", "UW", "T", "AX", "F", "AX", "L"],
    "incredible": ["IH", "N", "K", "R", "EH", "D", "AX", "B", "AX", "L"],
    "engine": ["EH", "N", "JH", "IH", "N"], "speech": ["S", "P", "IY", "CH"],
    "synthesis": ["S", "IH", "N", "TH", "AX", "S", "IH", "S"],
    "speak": ["S", "P", "IY", "K"], "speaking": ["S", "P", "IY", "K", "IH", "NG"],
    "listening": ["L", "IH", "S", "AX", "N", "IH", "NG"], "hear1": [],
    "break": ["B", "R", "EY", "K"], "bread": ["B", "R", "EH", "D"],
    "ready": ["R", "EH", "D", "IY"], "already": ["AO", "L", "R", "EH", "D", "IY"],
    "head1": [], "instead": ["IH", "N", "S", "T", "EH", "D"],
    "great1": [], "heart": ["HH", "AA", "R", "T"], "earth": ["ER", "TH"],
    "learn1": [], "search": ["S", "ER", "CH"], "early": ["ER", "L", "IY"],
}

VOWEL_LETTERS = "aeiouy"
UNSTRESSED_PREFIXES = ("dis", "con", "pro", "pre", "sub", "un", "re", "be", "de", "en", "ex", "in", "a")


def _ends_voiced(phones: list[str]) -> bool:
    if not phones:
        return False
    return phones[-1] in {"B", "D", "G", "V", "Z", "ZH", "DH", "M", "N", "NG", "L", "R", "W", "Y", "AA", "AO", "OW", "UW", "ER", "AH", "AY", "AW", "OY", "EY", "AE", "EH", "IH", "IY"}


def _apply_rules(w: str) -> list[str]:
    phones: list[str] = []
    i, n = 0, len(w)

    def prev_voiced() -> bool:
        return _ends_voiced(phones)

    while i < n:
        c = w[i]
        c2 = w[i : i + 2]
        c3 = w[i : i + 3]
        nxt = w[i + 1] if i + 1 < n else ""
        prev = w[i - 1] if i > 0 else ""

        if c3 == "igh":
            phones.append("AY"); i += 3; continue
        if c3 == "tch":
            phones.append("CH"); i += 3; continue
        if c3 == "sch":
            phones += ["S", "K"]; i += 2; continue
        if c3 == "ough" and i + 4 == n:
            phones += ["OW"]; i += 4; continue
        if c2 == "tion":
            phones += ["SH", "AX", "N"]; i += 4; continue
        if c2 == "sion":
            phones += ["ZH", "AX", "N"] if prev == "s" else ["SH", "AX", "N"]; i += 4; continue
        if c2 == "ing" and i + 3 == n:
            phones += ["IH", "NG"]; i += 3; continue
        if c2 == "tch":
            phones.append("CH"); i += 3; continue
        if c2 in ("sh",):
            phones.append("SH"); i += 2; continue
        if c2 == "ch":
            phones.append("CH"); i += 2; continue
        if c2 == "ph":
            phones.append("F"); i += 2; continue
        if c2 == "th":
            phones.append("DH" if (i == 0 and nxt in "eiy" and w not in ("thin", "think", "thing", "thick", "thief")) else "TH")
            i += 2; continue
        if c2 == "ck":
            phones.append("K"); i += 2; continue
        if c2 == "ng" and i + 2 == n:
            phones.append("NG"); i += 2; continue
        if c2 == "nk":
            phones += ["NG", "K"]; i += 2; continue
        if c2 == "qu":
            phones += ["K", "W"]; i += 2; continue
        if c2 == "wh":
            phones.append("W"); i += 2; continue
        if c2 == "gh":
            phones.append("G" if i == 0 else ""); i += 2; continue
        if c2 == "kn" and i == 0:
            phones.append("N"); i += 2; continue
        if c2 == "wr" and i == 0:
            phones.append("R"); i += 2; continue
        if c2 == "ps" and i == 0:
            phones.append("S"); i += 2; continue
        if c2 == "gn" and i == 0:
            phones.append("N"); i += 2; continue
        if c2 == "mb" and i + 2 == n:
            phones.append("M"); i += 2; continue
        if c in "aeiou" and nxt == "r":
            after = w[i + 2] if i + 2 < n else ""
            rc = {"a": "AA", "e": "ER", "i": "ER", "o": "AO", "u": "ER"}.get(c, "ER")
            if after and after not in VOWEL_LETTERS:
                phones += [rc, "R"]; i += 2; continue
        if c2 in ("ee", "ea"):
            phones.append("IY"); i += 2; continue
        if c2 == "oo":
            phones.append("UW"); i += 2; continue
        if c2 in ("ou", "ow"):
            phones.append("OW" if c2 == "ow" and i + 2 == n else "AW"); i += 2; continue
        if c2 in ("oi", "oy"):
            phones.append("OY"); i += 2; continue
        if c2 in ("ai", "ay", "ei", "ey"):
            phones.append("EY"); i += 2; continue
        if c2 == "oa":
            phones.append("OW"); i += 2; continue
        if c2 in ("au", "aw"):
            phones.append("AO"); i += 2; continue
        if c2 == "ie":
            phones.append("IY"); i += 2; continue
        if c2 in ("eu", "ew", "ue", "ui"):
            phones += ["Y", "UW"]; i += 2; continue
        if c == "y":
            phones.append("IY" if i + 1 == n or (i == 0 and nxt not in VOWEL_LETTERS) else "IH")
            i += 1; continue
        if c == "e":
            if i + 1 == n and len(w) > 2 and prev not in VOWEL_LETTERS + "l":
                i += 1; continue
            if i + 1 == n and len(w) > 2:
                i += 1; continue
            phones.append("EH"); i += 1; continue
        if c == "a":
            phones.append("EY" if (i + 1 == n and len(w) > 2) else "AE"); i += 1; continue
        if c == "i":
            if nxt == "n" and i + 2 == n and len(w) > 3:
                phones += ["AX", "N"]; i += 1; continue
            phones.append("IY" if (i + 1 == n and len(w) > 2) else "IH"); i += 1; continue
        if c == "o":
            phones.append("OW" if (i + 1 == n and len(w) > 2) else "AA"); i += 1; continue
        if c == "u":
            phones.append("AH"); i += 1; continue
        if c == "c":
            phones.append("S" if nxt in "eiy" else "K"); i += 1; continue
        if c == "g":
            if nxt in "eiy" and w not in ("get", "give", "girl", "together"):
                phones.append("JH")
            else:
                phones.append("G")
            i += 1; continue
        if c == "x":
            phones += ["K", "S"]; i += 1; continue
        if c == "j":
            phones.append("JH"); i += 1; continue
        if c == "s":
            if i + 1 == n and prev_voiced():
                phones.append("Z")
            else:
                phones.append("S")
            i += 1; continue
        if c == "z":
            phones.append("Z"); i += 1; continue
        if c == "h":
            phones.append("HH"); i += 1; continue
        if c == "w":
            phones.append("W"); i += 1; continue
        if c == "l":
            if i + 2 == n and nxt == "e" and prev not in VOWEL_LETTERS:
                phones += ["AX", "L"]; i += 2; continue
            phones.append("L"); i += 1; continue
        simple = {"m": "M", "n": "N", "p": "P", "b": "B", "t": "T", "d": "D", "k": "K", "f": "F", "v": "V", "r": "R"}
        if c in simple:
            phones.append(simple[c]); i += 1; continue
        i += 1

    return [p for p in phones if p]


def _strip_suffixes(w: str) -> str:
    return w


def word_to_phones(word: str) -> tuple[list[str], int]:
    """Returns (phonemes, stressed_vowel_index). -1 if monosyllabic/unknown."""
    w = word.lower().strip(".,!?;:\"'()[]")
    if not w:
        return [], -1
    if w in EXCEPTIONS:
        phones = list(EXCEPTIONS[w])
    else:
        w = w.replace("'", "")
        phones = _apply_rules(w)
    vowels = [k for k, p in enumerate(phones) if p in VOWELS_SET]
    if len(vowels) == 0:
        return phones, -1
    if len(vowels) == 1:
        return phones, vowels[0]
    idx = 0
    if len(vowels) >= 2:
        for pref in UNSTRESSED_PREFIXES:
            if w.startswith(pref) and len(w) > len(pref) + 2:
                offset = len(pref)
                later = [k for k in vowels if k >= 1 and k >= offset // 2]
                if later:
                    idx = later[0]
                break
    return phones, idx


VOWELS_SET = {
    "IY", "IH", "EY", "EH", "AE", "AA", "AO", "OW", "UH", "UW", "AH", "ER", "AX",
    "AY", "AW", "OY",
}

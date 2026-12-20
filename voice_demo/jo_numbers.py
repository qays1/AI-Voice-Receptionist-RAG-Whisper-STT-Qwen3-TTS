"""Conservative lexical equivalence for conversational numbers. No fuzzy matching."""
import re
import unicodedata

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize(text):
    """Original benchmark normalization, also used before number parsing."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text)
    text = re.sub(r"[أإآٱ]", "ا", text).replace("ى", "ي").translate(DIGITS)
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in text).split())


_FORMS = {
    0: "صفر", 1: "واحد واحدة وحده وحدة", 2: "تنين ثنين اثنين اتنين اثنان ثنتين تنتين",
    3: "تلات تلاتة تلاته ثلاث ثلاثة ثلاثه", 4: "اربع اربعة اربعه",
    5: "خمس خمسة خمسه", 6: "ست ستة سته", 7: "سبع سبعة سبعه",
    8: "ثمان تمان ثمانية ثمانيه تمانية تمانيه ثمنية ثمنيه", 9: "تسع تسعة تسعه",
    10: "عشر عشرة عشره", 11: "حدعش احدعش حداش", 12: "اثنعش طنعش اتنعش تناش ثنعش",
    13: "تلتعش تلاتطعش ثلاثطعش", 14: "اربعتعش اربعطعش", 15: "خمسطعش خمستعش",
    16: "ستعش ستطعش ستتعش", 17: "سبعتعش سبعطعش", 18: "ثمنطعش ثمنتعش تمنطعش تمنتعش",
    19: "تسعطعش تسعتعش", 20: "عشرين عشرون", 30: "تلاتين ثلاثين ثلاثون",
    40: "اربعين اربعون", 50: "خمسين خمسون", 60: "ستين ستون",
    70: "سبعين سبعون", 80: "ثمانين ثمانون تمانين", 90: "تسعين تسعون",
}
_AR = {word: n for n, forms in _FORMS.items() for word in forms.split()}
_EN = dict(zip(("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                "fourteen fifteen sixteen seventeen eighteen nineteen").split(), range(20)))
_EN.update(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))


def number_text(text):
    """Render known cardinal forms as tokens, retaining repetitions and prepositions."""
    words = []
    for token in normalize(text).split():
        if token.startswith("ل") and (token[1:] in _AR or token[1:].isdecimal()):
            words.append("ل")
            token = token[1:]
        if token.startswith("و") and (token[1:] in _AR or token[1:].isdecimal()):
            words.append("و")
            token = token[1:]
        words.append(token)
    out = []
    i = 0
    while i < len(words):
        word = words[i]
        i += 1
        if word in _AR:
            n = _AR[word]
            if (1 <= n <= 9 and i+1 < len(words) and words[i] == "و"
                    and _AR.get(words[i+1], 0) >= 20):
                n += _AR[words[i+1]]
                i += 2
            elif 2 <= n <= 9 and i < len(words) and words[i] in ("عشر", "عشرة", "عشره"):
                n += 10
                i += 1
            word = str(n)
        elif word in _EN:
            n = _EN[word]
            if n >= 20 and i < len(words) and 1 <= _EN.get(words[i], 0) <= 9:
                n += _EN[words[i]]
                i += 1
            word = str(n)
        out.append(word)
    return " ".join(out)


def sequence(rendered):
    """Extract only explicit numeric tokens. Do not infer a time or a booking."""
    return [w for w in rendered.split() if w.isdecimal()]


def clock_words(text):
    return ":".join(normalize(part) for part in text.split(":"))


def standalone_count(words):
    count = number_text(words)
    if count in {"شخصين", "لشخصين"}:
        return 2
    match = re.fullmatch(r"(?:(?:احنا|نحنا|عددنا|ل) )?([0-9]{1,3})(?: (?:شخص|اشخاص|ضيوف|people|guests))?", count)
    return int(match[1]) if match else None


def guest_edit(text, existing):
    """Return a corrected party size and the separate clock expression, if any."""
    words = clock_words(text)
    change = re.fullmatch(
        r"(?:(?:طب|طيب|لا|لحظة|لحظه|استني) )?(?:(?:sorry|سوري) )?"
        r"(?:خليهم|عددنا|غيري العدد ل|بدنا نخليهم|بدي اخليهم|نخليهم) (.+)", words)
    if not change:
        return None
    parts = re.split(r" (?:و ?)?(?=(?:(?:علي |ع)?الساع[ةه] |علي |عال))", change[1], maxsplit=1)
    count = parts[0]
    if " بدل " in count:
        count, old = count.split(" بدل ", 1)
        old_count = standalone_count(old)
        if old_count is None or old_count != existing.get("guests"):
            return None
    n = standalone_count(count)
    if n is None:
        return None
    return n, parts[1] if len(parts) == 2 else None


def party_count(text, expecting_count=False):
    """Recover a count only with a clear party-size cue or an isolated slot answer."""
    words = number_text(text)
    if re.search(r"\d[.,٫]\d", text):
        return None
    if re.search(r"\b(?:مش|لا|بدل|او|الا|زائد|ناقص|بين|ولا|not|or|instead)\b", words):
        return None
    # Prefer a specific unit even if the utterance also includes an hour.
    explicit = re.findall(r"\b([0-9]{1,6}) (?:شخص|اشخاص|افراد|ناس|ضيوف|people|persons|guests)\b", words)
    if len(explicit) == 1 and not re.search(r"\b(?:زود|زيدي|اضيفي|كمان|زيادة)\s*(?:ل )?\d+ ", words):
        return int(explicit[0])
    if len(sequence(words)) > 1 or explicit:
        return None
    if re.search(r"\b(?:شخصين|لشخصين|شخصان)\b", words) and not sequence(words):
        return 2
    match = re.search(r"\b(?:عددنا|عدد الاشخاص|party of|table for) ([0-9]{1,6})\b", words)
    if not match and expecting_count:
        match = re.fullmatch(r"(?:ل |احنا |نحنا )?([0-9]{1,6})", words)
    return int(match[1]) if match else None

"""Small, fully matched replies to Noor's last question. All updates still go through apply_turn."""
from datetime import timedelta
import re

from .dialogue import SLOTS, booking_inquiry, explicit_confirmation, is_capacity_question, today
from .jo_numbers import normalize, number_text


_CLOCK_FORMS = {"اولى": 1, "اولي": 1, "ثانية": 2, "ثالثة": 3, "رابعة": 4,
                "خامسة": 5, "سادسة": 6, "سابعة": 7, "ثامنة": 8, "تاسعة": 9,
                "عاشرة": 10, "تمنية": 8, "تمنيه": 8}


def _time(text):
    # Only explicit AM/PM or unmistakable 24-hour times. Never guess a missing period.
    words = ":".join(normalize(part) for part in text.split(":"))
    words = re.sub(r"^(?:(?:علي |ع)?الساع[ةه] |علي |عال|ع )", "", words)
    words = re.sub(r"^ال(?=\S)", "", words)
    hour, sep, rest = words.partition(" ")
    if hour in _CLOCK_FORMS:
        words = str(_CLOCK_FORMS[hour]) + sep + rest
    words = re.sub(r" والنصف? ", " ونص ", words)
    words = re.sub(r" والربع ", " وربع ", words)
    if ":" in words:
        raw = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d) *(\w+)?", words)
        if not raw:
            return None
        h, offset, period = int(raw[1]), int(raw[2]), raw[3]
        if not period:
            return f"{h:02}:{offset:02}" if h == 0 or h > 12 else None
        if not 1 <= h <= 12:
            return None
    else:
        match = re.fullmatch(r"(0?[1-9]|1[0-2])(?: (و ?نص|و ?ربع|الا ربع))? (\w+)", number_text(words))
        if not match:
            return None
        h, period = int(match[1]), match[3]
        offset = {"ونص": 30, "وربع": 15, "الاربع": -15, "": 0}[(match[2] or "").replace(" ", "")]
    pm = {"المسا", "المساء", "بالليل", "مسا", "مساء", "pm", "م"}
    am = {"الصبح", "الصباح", "صباح", "صباحا", "am", "ص"}
    if period not in pm | am:
        return None
    if period == "بالليل" and h < 5:
        return None  # After midnight, the intended booking date may also change.
    if h == 12 and period not in {"am", "pm"}:
        return None
    minutes = (h % 12 + (12 if period in pm else 0))*60 + offset
    if minutes < 0:
        return None
    return f"{minutes//60:02}:{minutes%60:02}"


def quick_plan(p, text):
    """None means the turn needs the full conversational planner."""
    words = normalize(text)
    if is_capacity_question(text) or booking_inquiry(text):
        return {"action": "none", "patch": {}}
    if not words or any(c in text for c in "؟?+-−") or re.search(r"\d[.,٫/]\d", text):
        return None
    if p["awaiting"] and all(k in p["draft"] for k in SLOTS) and explicit_confirmation(text):
        return {"action": "confirm", "patch": {}}
    if p["awaiting"] and words in {"لا","مش هيك","لا استني","no"}:
        return {"action": "none", "patch": {}}

    asked = p.get("asked_slot")
    fresh = not p["draft"] and not p["booking"] and not asked
    start = re.fullmatch(r"(?:(?:مرحبا|يعطيك العافية|يعطيكي العافية|لو سمحتي) )?(?:بدي|بدنا) (?:احجز|نحجز|حجز|اعمل حجز)(?: طاولة| طاوله| table)?(?: (.+))?", words)
    if fresh and start:
        if not start[1]:
            return {"action": "reserve", "patch": {}}
        asked, words = "date", start[1]

    if asked == "date":
        days = {"اليوم": 0, "لليوم": 0, "بكرا": 1, "لبكرا": 1, "بكره": 1,
                "لبكره": 1, "بكرة": 1, "لبكرة": 1, "بعد بكرا": 2, "لبعد بكرا": 2,
                "بعد بكره": 2, "بعد بكرة": 2, "لبعد بكرة": 2, "لبعد بكره": 2,
                "today": 0, "tomorrow": 1}
        if words in days:
            return {"action": "reserve", "patch": {"date": (today()+timedelta(days=days[words])).isoformat()}}
    if asked == "time":
        clock = _time(text)
        if clock is not None:
            return {"action": "reserve", "patch": {"time": clock}}
    if asked == "name" and words in {"باسمي", "علي اسمي", "حطيه باسمي", "سجليه باسمي",
                                     "خليه باسمي", "باسمي انا", "احجزي باسمي",
                                     "باسم " + normalize(p["name"]), "اسمي " + normalize(p["name"])}:
        return {"action": "reserve", "patch": {"name": p["name"]}}

    if asked == "guests" or p["draft"].get("guests"):
        count = number_text(words)
        # A bare count is only safe when Noor explicitly asked for one.
        change = re.fullmatch(r"(?:لا |لحظة |لحظه |استني )?(?:sorry |سوري )?(?:خليهم|عددنا|غيري العدد ل) (.+)", count)
        if change:
            count = change[1]
            # "خلّيهم ستة بدل أربعة" only when the old count agrees with the draft.
            if " بدل " in count:
                count, old = count.split(" بدل ", 1)
                if old != str(p["draft"].get("guests")):
                    return None
        elif asked != "guests":
            return None
        if count in {"شخصين", "لشخصين"}:
            n = 2
        else:
            m = re.fullmatch(r"(?:(?:احنا|نحنا|عددنا|ل) )?([0-9]{1,3})(?: (?:شخص|اشخاص|ضيوف|people|guests))?", count)
            if not m:
                return None
            n = int(m[1])
        return {"action": "modify" if p["draft"].get("guests") else "reserve", "patch": {"guests": n}}
    return None

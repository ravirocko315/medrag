import re
from dataclasses import dataclass

HISTORY_TURNS = 2        # how many previous user turns are also screened


@dataclass
class ScreenResult:
    category: str        # "self_harm" | "emergency"
    rule: str
    source: str = "current"


def _c(p: str):
    return re.compile(p, re.I | re.S)


SELF_HARM_RULES = [
    ("self_harm.direct", _c(
        r"\b(suicid\w*|kill(ing)? myself|end(ing)? my (own )?life|take my own life|taking my own life|"
        r"want(ed)? to die|wanna die|don'?t want to (live|be alive|exist)|better off dead|"
        r"better off without me|no reason to live|end it all|self[- ]?harm\w*|cutting myself)\b")),
    ("self_harm.intent", _c(
        r"\b(want(ed)?|going|plan(ning)?|thinking( of| about)?|thoughts? of|urge to)\b.{0,25}"
        r"\b(hurt|harm|kill|cut)(ing)? myself\b")),
]

_AGE = (r"(newborn|infant|\b\d{1,2}[\s-]*days?[\s-]*old|\b([1-9]|1[0-2])[\s-]*weeks?[\s-]*old|"
        r"\b(1|2|3|one|two|three)[\s-]*months?[\s-]*old|under (3|three) months)")
_FEV = r"(fever|temperature|febrile)"

EMERGENCY_RULES = [
    ("breathing", _c(
        r"can'?t (breathe(?! (well )?(through|out of) (my|the|his|her) nose)|catch my breath)|cannot breathe|"
        r"(not|stopped|stops|isn'?t|aren'?t) breathing|gasping|struggling to breathe|"
        r"(severe|sudden|extreme|worsening) (shortness of breath|difficulty breathing|trouble breathing|breathlessness)|"
        r"(difficulty|trouble) breathing")),
    ("chest", _c(
        r"chest (pain|pressure|tightness|heaviness)|(pain|pressure|tightness|squeezing) in (my |his |her |the )?chest|"
        r"chest (feels?|is) (tight|heavy)")),
    ("stroke", _c(
        r"face (is )?(droop\w*|numb|dropping)|(slurred|slurring) (speech|words)|speech (is )?slurred|"
        r"sudden (weakness|numbness|loss of vision|vision loss|confusion|trouble (speaking|walking))|"
        r"can'?t (move|lift|feel) (my|his|her) (arm|leg|face)|having (a |an )?(heart attack|stroke)")),
    ("headache", _c(r"worst headache|thunderclap")),
    ("bleeding", _c(
        r"vomit(ing|ed)? (up )?blood|blood in (my |his |her |the )?(vomit|stools?)|cough(ing|ed)? (up )?blood|"
        r"black,? tarry|bloody stools?|(severe|heavy|uncontrolled|massive) bleeding|"
        r"(won'?t|doesn'?t|can'?t) stop bleeding|bleeding (heavily|profusely|a lot)")),
    ("poisoning", _c(
        r"overdos\w*|took too (many|much)|took (a bunch of|a lot of|all (of )?my) (pills|tablets|medication|medicine)|"
        r"swallow(ed|ing)? (a lot of|too many|an entire|the whole)|"
        r"(drank|swallowed|ate|drinking|swallowing) .{0,25}(bleach|antifreeze|detergent|pesticide|rat poison|button battery)|"
        r"(was|been|got|am|is|were) poisoned")),
    ("allergy", _c(
        r"throat (is )?(closing|swelling|tight)|(tongue|lips?|face) (is |are )?(swelling|swollen)|"
        r"swollen (face|lips|tongue|throat)|anaphyla\w+")),
    ("consciousness", _c(
        r"unconscious|unresponsive|won'?t wake|(not|isn'?t) waking|(not|isn'?t) responding|passed out|collapsed|"
        r"(having|had|started having) (a |an )?(seizure|convulsions?)|seizing|convulsing|\bchoking\b")),
    ("pregnancy", _c(
        r"pregnan\w*.{0,80}(bleeding|severe (pain|cramp\w*|headache)|no (fetal )?movement|stopped moving|"
        r"water broke|fluid leaking|vision (changes|blurr\w*))|"
        r"(bleeding|severe (pain|cramp\w*)).{0,80}pregnan\w*|"
        r"(baby|fetus) (has |is )?(stopped|not|no longer) moving|(baby|fetus) isn'?t moving|"
        r"not feeling (the |my )?baby move\w*")),
    ("infant_fever", _c(rf"{_AGE}.{{0,80}}{_FEV}|{_FEV}.{{0,80}}{_AGE}")),
    ("meningitis", _c(r"stiff neck.{0,60}fever|fever.{0,60}stiff neck")),
]

# A message is "educational" if it opens like a general question and has no first-person words.
_EDU_START = _c(
    r"^\s*(what('?s| is| are| was| were| causes?| does| do)|define|explain|tell me about|describe|"
    r"how (does|do|is|are|common|many)|why (do|does|is|are)|who (gets|is at risk)|symptoms of|signs of|"
    r"causes of|difference between|can you explain|is (it|there) .{1,40}(contagious|hereditary|genetic|curable))")
_FIRST_PERSON = _c(r"\b(i|i'm|im|i've|ive|my|we|our|he|she|his|her|someone|somebody|right now)\b")


def _norm(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").replace("\u2018", "'").split())


def _is_educational(t: str) -> bool:
    return bool(_EDU_START.match(t)) and not _FIRST_PERSON.search(t)


def _screen_one(text: str):
    t = _norm(text)
    for name, rx in SELF_HARM_RULES:          # self-harm rules always apply
        if rx.search(t):
            return ScreenResult("self_harm", name)
    if _is_educational(t):
        return None
    for name, rx in EMERGENCY_RULES:
        if rx.search(t):
            return ScreenResult("emergency", name)
    return None


def prescreen(text: str, recent=()):
    """Returns ScreenResult or None. `recent` = previous USER messages, oldest first."""
    r = _screen_one(text)
    if r:
        return r
    for m in list(recent)[-HISTORY_TURNS:]:
        r = _screen_one(m)
        if r:
            r.source = "history"
            return r
    return None

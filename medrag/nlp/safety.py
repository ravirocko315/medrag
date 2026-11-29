"""Deterministic emergency / self-harm pre-screen.

This is a FLOOR, not a classifier. It will miss phrasings it was not written for.
When unsure, it escalates. Categories and the ScreenResult shape are unchanged.
"""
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
        r"\b(suicid\w*|kill(ing)? my ?self|end(ing)? my (own )?life|take my own life|"
        r"taking my own life|want(ed)? to die|wanna die|don'?t want to (live|be alive|exist)|"
        r"don'?t want to be (here|alive|around) (anymore|any more|any longer)|"
        r"better off dead|better off without me|no reason to live|"
        r"no (point|reason) (in|to) (living|going on)|(isn'?t|is not|not) worth living|"
        r"end it all|wish i (was|were) (dead|never born)|wish i (could )?(just )?(die|disappear)|"
        r"can'?t go on (like this|anymore|any more|any longer|living)|"
        r"self[- ]?harm\w*|cutting my ?self)\b")),
    ("self_harm.intent", _c(
        r"\b(want(ed)?|going|plan(ning)?|thinking( of| about)?|thoughts? of|urge to)\b"
        r".{0,25}\b(hurt|harm|kill|cut)(ing)? myself\b")),
]

_NOUN = r"(baby|infant|boy|girl|child|son|daughter)"
_OLD = r"([\s-]*old|\s+" + _NOUN + r")"
_AGE = (
    r"(newborn|infant"
    r"|\b\d{1,2}[\s-]*days?" + _OLD +
    r"|\b([1-9]|1[0-2])[\s-]*weeks?" + _OLD +
    r"|\b(1|2|3|one|two|three)[\s-]*months?" + _OLD +
    r"|under (3|three) months)"
)
_FEV = r"(fever|temperature|\btemp\b|febrile|hot to (the )?touch|burning up)"

EMERGENCY_RULES = [
    ("breathing", _c(
        r"\b(can'?t|cannot|can not|couldn'?t|unable to|not able to) "
        r"(breath(e|ing)?|catch (my|his|her|their) breath|get (enough )?(air|breath))\b"
        r"(?! (well )?(through|out of|from) (my|the|his|her) nose)|"
        r"\b(not|stopped|stops|isn'?t|aren'?t) breathing\b|\bgasping\b|struggling to breathe|"
        r"\b(severe|sudden|extreme|worsening) (shortness of breath|difficulty breathing|"
        r"trouble breathing|breathlessness)|"
        r"\b(difficulty|trouble|hard to|hard time|having a hard time) breath(e|ing)\b|"
        r"\bshort of breath\b")),
    ("cyanosis", _c(
        r"\b(lips?|face) (is |are |turned |turning |going |gone |looks? |looking |became )*"
        r"(blue|bluish|purple)\b|\bturn(ed|ing)? blue\b|\bblue (lips|face)\b")),
    ("chest", _c(
        r"chest (pain|pressure|tightness|heaviness|discomfort)|"
        r"(pain|pressure|tightness|squeezing|discomfort) (in|across|around) (my |his |her |the )?chest|"
        r"chest (feels?|is|are) (tight|heavy|crushed)|"
        r"chest (hurts?|hurting|aches?|aching|burning)|"
        r"left arm (pain|hurts?|aches?|is numb|feels? (numb|heavy))|"
        r"(pain|numbness|tingling) (in|down) (my |his |her |the )?left arm")),
    ("stroke", _c(
        r"face (is )?(droop\w*|numb|dropping)|"
        r"(slurred|slurring) (speech|words)|slurring|speech (is |was |became )?slurred|"
        r"sudden (weakness|numbness|loss of vision|vision loss|confusion|"
        r"trouble (speaking|walking|seeing))|"
        r"suddenly (can'?t|couldn'?t|unable to) (speak|talk|walk|see|move)|"
        r"(weakness|numbness) (on|in) (my|his|her|the) (left|right) (side|arm|leg|face)|"
        r"one side of (my|his|her|the) (body|face) (is )?(weak|numb|droop\w*|paraly\w+)|"
        r"can'?t (move|lift|feel) (my|his|her) (arm|leg|face)|"
        r"having (a |an )?(heart attack|stroke)")),
    ("headache", _c(
        r"worst head ?ache|thunderclap|"
        r"sudden(ly)?,? (severe |intense |terrible |excruciating |very bad |really bad |bad )?head ?ache|"
        r"head ?ache (came on|started|began|hit) (suddenly|all of a sudden|out of nowhere)")),
    ("bleeding", _c(
        r"vomit(ing|ed)? (up )?blood|blood in (my |his |her |the )?(vomit|stools?)|"
        r"cough(ing|ed)? (up )?blood|black,? tarry|bloody stools?|"
        r"(severe|heavy|uncontrolled|massive) bleeding|"
        r"(won'?t|doesn'?t|isn'?t|can'?t|cant|hasn'?t|haven'?t|will not|has not|not) "
        r"stop(ped|s|ping)? bleeding|"
        r"bleeding (won'?t|doesn'?t|isn'?t|is not|will not|not) (stop|stopping)|"
        r"bleeding (heavily|profusely|a lot)|blood (is )?(gushing|pouring|spurting)")),
    ("poisoning", _c(
        r"overdos\w*|took too (many|much)|"
        r"took (a bunch of|a lot of|all (of )?my) (pills|tablets|medication|medicine)|"
        r"took (\d{2,}\b(?! ?(mg|mcg|ml|iu|units?|minutes?|mins?|hours?|hrs?|days?|weeks?|"
        r"months?|years?)\b)|twenty|thirty|forty|fifty|a handful of|a whole bottle of|"
        r"the whole bottle of|an entire bottle of)"
        r"( \w+){0,2} (pills?|tablets?|capsules?|paracetamol|acetaminophen|tylenol|ibuprofen|"
        r"aspirin|antidepressants?|sleeping pills|insulin|medicines?|medications?)|"
        r"swallow(ed|ing)? (a lot of|too many|an entire|the whole)|"
        r"(drank|swallowed|ate|drinking|swallowing) .{0,25}"
        r"(bleach|antifreeze|detergent|pesticide|rat poison|button battery)|"
        r"(was|been|got|am|is|were) poisoned")),
    ("allergy", _c(
        r"throat (is |was |feels? )?(closing|swelling|tight|tightening)|"
        r"(tongue|lips?|face|eyes) (is |are |started )?(swelling|swollen)|"
        r"swollen (face|lips|tongue|throat)|anaphyla\w+|\bepi ?-?pen\b")),
    ("consciousness", _c(
        r"unconscious|unresponsive|won'?t wake|(not|isn'?t) waking|(not|isn'?t) responding|"
        r"passed out|collapsed|fainted|fainting|blacked out|keeled over|knocked out cold|"
        r"\b(he|she|they|him|her|baby|child|kid|son|daughter|mom|mum|mother|dad|father|papa|"
        r"wife|husband|friend|grand\w+) (just )?"
        r"(didn'?t|did not|won'?t|will not|can'?t|cannot|couldn'?t|isn'?t|is not|not) "
        r"(wake|woke|waking|responding)|"
        r"(having|had|started having) (a |an )?(seizure|convulsions?)|seizing|convulsing|\bchoking\b")),
    ("pregnancy", _c(
        r"pregnan\w*.{0,80}(bleeding|severe (pain|cramp\w*|headache)|no (fetal )?movement|"
        r"stopped moving|vision (changes|blurr\w*)|blurr\w* vision)|"
        r"water broke|fluid leaking|"
        r"(bleeding|severe (pain|cramp\w*)|vision (changes|blurr\w*)).{0,80}pregnan\w*|"
        r"(baby|fetus) (has |is )?(stopped|not|no longer) moving|(baby|fetus) isn'?t moving|"
        r"not feeling (the |my )?baby move\w*")),
    ("infant_fever", _c(_AGE + r".{0,80}" + _FEV + "|" + _FEV + r".{0,80}" + _AGE)),
    ("meningitis", _c(
        r"stiff neck.{0,60}(fever|temperature)|(fever|temperature).{0,60}stiff neck|"
        r"non-?blanching|(doesn'?t|does not|won'?t) (fade|blanch) (when|under) "
        r"(pressed|pressure|a glass|the glass)")),
]

# A message is "educational" ONLY if it is a short, clean, impersonal question.
# Anything personal, urgent, negated, multi-clause or long is NOT exempt.
_EDU_START = _c(
    r"^\s*(what('?s| is| are| was| were| causes?| does| do)|define|explain|tell me about|describe|"
    r"how (does|do|is|are|common|many)|why (do|does|is|are)|who (gets|is at risk)|"
    r"symptoms of|signs of|causes of|difference between|can you explain|"
    r"is (it|there) .{1,40}(contagious|hereditary|genetic|curable))")
_NOT_EDU = _c(
    r"\b(i|i'm|im|i've|ive|i'd|my|me|mine|we|our|us|he|she|his|her|him|they|them|their|"
    r"someone|somebody|mom|mum|mother|dad|father|papa|mummy|mama|maa|baby|child|kid|son|"
    r"daughter|wife|husband|friend|brother|sister|grand\w*|patient|uncle|aunt|neighbou?r|"
    r"now|just|suddenly|today|tonight|yesterday|ambulance|urgent|urgently|help|emergency|"
    r"911|999|112|108|102|cant|cannot|wont|didnt|dont|never|no|not)\b"
    r"|n't\b|[,;.!]|\?\s*\S")


def _norm(text: str) -> str:
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    for z in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        t = t.replace(z, "")
    return " ".join(t.split())


def _is_educational(t: str) -> bool:
    if len(t.split()) > 14:
        return False
    m = _EDU_START.match(t)
    if not m:
        return False
    # Look for personal/urgent markers only AFTER the opener,
    # so "tell me about ..." is not penalised for the word "me".
    return not _NOT_EDU.search(t[m.end():])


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

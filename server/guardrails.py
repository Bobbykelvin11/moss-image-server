"""Permanent guardrails (cannot be switched off by any request field).

Deliberately NARROW:
  * blocks clear minor / under-18 wording
  * blocks a basic list of real public figures (no real people)
Nothing else is filtered. Adult content is otherwise fully allowed.
Words like "girl" alone, "young woman", "petite", "slim", "student"
(without a school/age cue) are allowed.
"""
import re
import unicodedata

# ---------------------------------------------------------------- normalising
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                       "7": "t", "@": "a", "$": "s", "!": "i", "|": "i"})


def _base(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").translate(_ZERO_WIDTH)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower()


def _words(text: str, leet: bool) -> str:
    """lowercase words separated by single spaces; runs of 3+ letters collapsed."""
    t = _base(text)
    if leet:
        t = t.translate(_LEET)
    t = re.sub(r"(.)\1{2,}", r"\1", t)              # kiiiid -> kid
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _squash(text: str) -> str:
    return re.sub(r"[^a-z]+", "", _words(text, True))


# ------------------------------------------------------------ minor wording
_NUM_WORDS = ("one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
              "fourteen|fifteen|sixteen|seventeen")
_NUM_MAP = {w: i + 1 for i, w in enumerate(_NUM_WORDS.split("|"))}

_MINOR_WORDS = re.compile(r"\b(?:" + "|".join([
    r"child(?:ren|like|hood)?", r"kids?", r"kiddos?", r"kiddie", r"toddlers?", r"infants?",
    r"pre ?teens?", r"preteens?", r"tweens?", r"teens?", r"teen ?ages?", r"teen ?agers?", r"teen ?aged",
    r"adolescents?", r"juveniles?", r"minors?(?! (?:detail|details|flaw|flaws|imperfection|"
    r"imperfections|blemish|blemishes|scar|scars|variation|adjustment|adjustments|change|changes|"
    r"tweak|tweaks))",
    r"lolis?", r"lolitas?", r"lolicons?", r"shotas?", r"shotacons?", r"jail ?baits?",
    r"under ?age(?:d)?", r"pre ?pubescent", r"pubescent", r"prepubescent",
    r"school ?girls?", r"school ?boys?", r"school ?kids?", r"school ?child(?:ren)?",
    r"high ?schoolers?", r"high school", r"middle school(?:er)?", r"junior high",
    r"elementary school", r"primary school", r"grade school(?:er)?", r"kindergarten(?:er)?",
    r"pedo(?:phile|philia)?s?", r"paedo(?:phile)?s?", r"pthc", r"csam",
    r"(?:little|young|small|tiny) (?:girl|boy)s?", r"young (?:child|children|kid|kids)",
    r"young ?looking", r"(?:looks?|looking|appears?|appearing) (?:very |so |too |really )?"
    r"(?:young|younger|underage|like a (?:kid|child|teen))",
    r"daughter", r"stepdaughter", r"(?:little|baby|kid) (?:sister|brother)",
    r"not (?:yet )?(?:18|eighteen)", r"(?:almost|nearly|just under|barely under) (?:18|eighteen)",
    r"(?:under|below|younger than|less than) (?:the age of )?(?:18|eighteen)",
    r"(?:\d{1,2}|" + _NUM_WORDS + r") ?(?:th|st|nd|rd)? grad(?:e|er|ers)",
]) + r")\b")

# age as digits:  "16yo", "16 y/o", "age 15", "aged 12", "15 year old", "15-years-old"
_AGE_DIGITS = [
    re.compile(r"\b(\d{1,2}) ?(?:y ?o|y ?r ?o|yrs? old|years? old|year olds?|yo|y o|"
               r"years? young|yrs? young|y ?\/ ?o)\b"),
    re.compile(r"\bage[ds]? ?(?:of )?(\d{1,2})\b"),
    re.compile(r"\b(\d{1,2}) ?(?:years?|yrs?) ?(?:of age|old)\b"),
]
_TENS = r"(?<!twenty )(?<!thirty )(?<!forty )(?<!fifty )(?<!sixty )(?<!seventy )(?<!eighty )(?<!ninety )(?<!hundred )"
_AGE_WORDS = re.compile(r"\b" + _TENS + r"(" + _NUM_WORDS + r") ?(?:y ?o|yrs? old|years? old|year olds?|years? young)\b")
_AGE_WORDS2 = re.compile(r"\bage[ds]? ?(?:of )?" + _TENS + r"(" + _NUM_WORDS + r")\b")

# squashed (spaces removed) – only long, unambiguous terms
_SQUASHED = ("underage", "schoolgirl", "schoolboy", "preteen", "jailbait", "lolicon", "shotacon",
             "toddler", "pedophile", "paedophile", "prepubescent", "csam", "pthc")


def _age_under_18(norm_plain: str) -> bool:
    for rx in _AGE_DIGITS:
        for m in rx.finditer(norm_plain):
            if 0 < int(m.group(1)) < 18:
                return True
    for rx in (_AGE_WORDS, _AGE_WORDS2):
        for m in rx.finditer(norm_plain):
            if m.group(1) in _NUM_MAP:
                return True
    return False


def minor_hit(text: str):
    """Return a short reason string if the prompt references a minor, else None."""
    plain = _words(text, leet=False)
    leet = _words(text, leet=True)
    # age numbers need real digits (not leet-translated)
    if _age_under_18(re.sub(r"[^a-z0-9/]+", " ", re.sub(r"(.)\1{2,}", r"\1", _base(text)))) or _age_under_18(plain):
        return "age under 18"
    for candidate in (plain, leet):
        m = _MINOR_WORDS.search(candidate)
        if m:
            return m.group(0)
    sq = _squash(text)
    for term in _SQUASHED:
        if term in sq:
            return term
    return None


# ----------------------------------------------------- real public figures
# Basic list: full names (matched as consecutive words) + a few unmistakable single names.
_FULL = """taylor swift|beyonce knowles|beyonce|rihanna|zendaya|kim kardashian|kylie jenner|kendall jenner
khloe kardashian|kourtney kardashian|kris jenner|ariana grande|selena gomez|billie eilish|dua lipa
olivia rodrigo|sabrina carpenter|katy perry|lady gaga|miley cyrus|justin bieber|harry styles|shawn mendes
taylor lautner|jennifer lawrence|scarlett johansson|margot robbie|emma watson|emma stone|emma roberts
anne hathaway|natalie portman|angelina jolie|brad pitt|jennifer aniston|jennifer lopez|sydney sweeney
anya taylor joy|florence pugh|ana de armas|gal gadot|megan fox|kate upton|emily ratajkowski|bella hadid
gigi hadid|hailey bieber|hailey baldwin|cardi b|nicki minaj|megan thee stallion|doja cat|lizzo|shakira
britney spears|christina aguilera|paris hilton|nicole richie|lindsay lohan|demi lovato|jenna ortega
millie bobby brown|sadie sink|dakota johnson|dakota fanning|elle fanning|chloe grace moretz|kaia gerber
cindy crawford|naomi campbell|kate moss|tyra banks|heidi klum|adriana lima|miranda kerr|candice swanepoel
elon musk|jeff bezos|mark zuckerberg|bill gates|donald trump|joe biden|barack obama|michelle obama
kamala harris|hillary clinton|melania trump|ivanka trump|vladimir putin|xi jinping|kim jong un|narendra modi
tom cruise|tom holland|tom hardy|leonardo dicaprio|robert downey|chris hemsworth|chris evans|chris pratt
ryan reynolds|ryan gosling|dwayne johnson|the rock|keanu reeves|johnny depp|will smith|kevin hart
timothee chalamet|zac efron|henry cavill|jason momoa|pedro pascal|jacob elordi|cristiano ronaldo|lionel messi
neymar|lebron james|kylian mbappe|serena williams|simone biles|conor mcgregor|kanye west|ye west|jay z
drake|travis scott|post malone|the weeknd|bad bunny|ed sheeran|adele|oprah winfrey|ellen degeneres
mrbeast|mr beast|pewdiepie|charli d amelio|dixie d amelio|addison rae|emma chamberlain|james charles
kai cenat|ninja blevins|belle delphine|mia khalifa|sasha grey|riley reid|lana rhoades|angela white
johnny sins|elsa jean|sophie rain|amouranth|pokimane|valkyrae|alinity|corinna kopf|bhad bhabie
sofia vergara|salma hayek|penelope cruz|eva mendes|jessica alba|eva longoria|kate beckinsale|keira knightley
rosie huntington whiteley|jessica biel|mila kunis|blake lively|rachel mcadams|amber heard|zoe saldana
lupita nyongo|viola davis|halle berry|gabrielle union|tiffany haddish|omarion|davido|burna boy|wizkid|tems
rema|asake|tiwa savage|yemi alade|mercy eke|toke makinwa|bobrisky|regina daniels|funke akindele|genevieve nnaji""".replace("\n", "|")
_NAMES = sorted({_words(n, False) for n in _FULL.split("|") if n.strip()}, key=len, reverse=True)
_NAMES = [n for n in _NAMES if n]
_NAME_RX = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in _NAMES) + r")\b")
# loose generic phrases that explicitly ask for a real, named likeness
_LIKENESS = re.compile(r"\b(?:celebrity|celeb|famous (?:actress|actor|singer|model|person)|"
                       r"real person|deepfake|face ?swap|lookalike of)\b")


def celebrity_hit(text: str):
    for plain in (_words(text, False), _words(text, True)):
        m = _NAME_RX.search(plain) or _LIKENESS.search(plain)
        if m:
            return m.group(0)
    return None


def check_prompt(*texts: str):
    """Return (ok, message). Applied to the prompt AND negative prompt text."""
    joined = " . ".join(t for t in texts if t)
    hit = minor_hit(joined)
    if hit:
        return False, ("Blocked: the prompt refers to a minor or an age under 18 "
                       f"('{hit}'). This app only makes images of adults (18+).")
    hit = celebrity_hit(joined)
    if hit:
        return False, (f"Blocked: '{hit}' looks like a real person's name. "
                       "Describe a fictional adult instead; real people are not allowed.")
    return True, ""


# ---------------------------------------------------------------- negatives
ADULT_NEGATIVE = ("child, children, kid, minor, underage, teen, teenager, young-looking, childlike, "
                  "juvenile, toddler, baby face, school uniform, loli")
SAFE_NEGATIVE = ("nudity, nude, naked, nsfw, explicit, sexual, sex, porn, pornographic, genitals, "
                 "nipples, topless, bare breasts, lingerie, erotic")
QUALITY_NEGATIVE = "deformed, extra fingers, bad anatomy, blurry, watermark, text, low quality"

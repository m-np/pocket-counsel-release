"""M1: question subjects for T2 items, with a uniqueness gate.

The agent sees only the question and searches the whole corpus, so a subject
must point to one section. See Subjects for the two allowed subjects.

Deadlines also need the event the period counts from (the extractor's anchor).
Rows with no anchor, a fixed-date anchor, or an anchor that points elsewhere
("such", "subparagraph") are dropped.
"""
import re
from collections import defaultdict

GENERIC = {"penalties", "penalty", "criminal penalties", "criminal penalty", "civil penalties",
           "civil penalty", "violations", "violations of law", "violation", "enforcement",
           "definitions", "definition", "reports", "report", "report to congress",
           "reports to congress", "administration", "regulations", "rules and regulations",
           "general provisions", "applicability", "effective date", "authorization of appropriations",
           "limitation of actions", "statute of limitations", "jurisdiction", "venue",
           "post office", "investigations", "exemptions", "procedure", "remedies"}
# A heading is vague if it has no topic word (all words procedural), or if at least
# CONTAINED_MAX other headings contain all its words ("Sexual abuse" sits inside
# "Aggravated sexual abuse" and "Sexual abuse of a minor"). A word-frequency rule was
# tried first and dropped specific offenses such as "Bank fraud" (2026-11-07).
CONTAINED_MAX = 2
PROCEDURAL = set("""penalties penalty violations violation enforcement provisions provision orders order terms
required suspension termination membership council duties powers title records application applicability reports
report annual notice procedure procedures review general investigations investigation actions action proceedings
fees time rules rule rulemaking process committee approval amendments sanctions administrative civil criminal
chapter certification accreditation standards congress commission board secretary making authority issuance
regulations regulation definitions construction operation information disclosure disclosures requirements
requirement prohibited prohibition prohibitions offenses offense limitations exemptions exemption conditions
miscellaneous effect effective date authorization appropriations relief remedies jurisdiction venue other matters
related generally election elections office""".split())
VAGUE_STOP = {"of", "and", "or", "the", "for", "to", "in", "a", "an", "on", "by", "at", "from", "with",
              "etc", "any", "other", "as", "its", "against", "into", "under", "certain"}
NOTE = re.compile(r"catchline|Pub\. ?L\.|So in original|amended to conform|\bSection \d", re.I)
PREP = {"of": "after", "following": "after", "from": "after"}   # "within 30 days of X" = after X
MIN_WORDS = 2                       # one-word headings ("Bribery") get the chapter
ANCHOR_MAX_WORDS = 14
ANCHOR_BAD = re.compile(r"^(?:that|which|it|them|this|these|those)\b"
                        r"|\b(?:such|said|thereof|therein|thereto|paragraph|subparagraph|subsection"
                        r"|clause|section|chapter|title)\b")
ANCHOR_END_BAD = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or",
                  "the", "to", "under", "with", "final", "said"}
# Proper names kept capitalized in chapter names. A fixed list: a capital-letter
# vote over headings gave forms like "Labor-management" and "securities Investor".
PROPER = ["United States", "Congress", "Federal Trade Commission", "Securities and Exchange Commission",
          "Department of Defense", "Department of Labor", "Department of Justice", "Department of Commerce",
          "Secretary of Labor", "Secretary of Commerce", "Attorney General", "President", "America",
          "American", "Indian", "Indians", "District of Columbia", "Puerto Rico", "Internet",
          "Olympic", "Paralympic", "National Institute of Standards and Technology",
          "Guam", "Virgin Islands", "American Samoa", "Northern Mariana Islands"] + [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
    "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
    "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico",
    "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
    "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming"]


def key(heading):
    return re.sub(r"\s+", " ", heading.strip().rstrip(".").lower())


def core(heading):
    """The part of a heading used in a question: cut at the first ';' and without
    a trailing ', penalty' part. Uniqueness is checked on this text."""
    h = heading.strip().rstrip(".").split(";")[0]
    h = re.sub(r"\s*,\s*(?:criminal )?penalt(?:y|ies)\b.*$", "", h)
    return h.strip()


def case_words(text):
    """Chapter heading to question text: lower case, cut at the first ';',
    proper names restored from PROPER.
    'AGE DISCRIMINATION IN EMPLOYMENT' -> 'age discrimination in employment'."""
    t = re.sub(r"\s+", " ", text.split(";")[0].strip().rstrip(".]").lower())
    for name in sorted(PROPER, key=len, reverse=True):
        t = re.sub(rf"\b{re.escape(name.lower())}\b", name, t)
    return t


def lower_first(text):
    """Section headings are already in sentence case: lower the first letter
    unless the heading starts with a proper name or acronym ("HOME Investment",
    "Palo Alto Battlefield")."""
    if any(text.lower().startswith(n.lower()) for n in PROPER):
        return text
    parts = text.split()
    if parts and (len(parts[0]) > 1 and parts[0].isupper()):
        return text
    if len(parts) > 1 and parts[1][:1].isupper() and parts[1].lower() not in ANCHOR_END_BAD:
        return text
    return text[:1].lower() + text[1:]


class Subjects:
    """Pick a subject that points to one section:
    1. "heading": the section heading alone, if specific and no usable section shares it;
    2. "chapter": the chapter name alone, if no other section in the chapter has this
       slot (for deadlines: this event).
    Otherwise the row is dropped. Heading plus chapter was tried in sample v3 and
    removed: questions must not name a section or chapter (Mandar's review)."""

    def __init__(self, sections, units, slots=()):
        """sections: usable section rows. units: unit_id -> {"heading": ...}.
        slots: all extracted slot rows (any distinct count), for the chapter step."""
        self.by_heading = defaultdict(set)
        for r in sections:
            self.by_heading[key(core(r["heading"]))].add(r["section_id"])
        self.slot_sections = defaultdict(set)
        self.anchor_sections = defaultdict(set)
        for r in slots:
            self.slot_sections[(r["unit_id"], r["slot"])].add(r["section_id"])
            if r.get("anchor"):
                self.anchor_sections[(r["unit_id"], r["anchor"])].add(r["section_id"])
        self.units = units
        self.head_words = [set(self._words(core(r["heading"]))) for r in sections]

    @staticmethod
    def _words(text):
        return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in VAGUE_STOP]

    def vague(self, kind, sub):
        """Reason a question subject is unusable, or None (decisions.md, M1 step 12).
        Checked after the wording draw, so dropping an item changes no other item.
        - heading subject with no topic word ("Penalties for violations", "Powers of
          Council"), or whose words all appear in CONTAINED_MAX or more other headings
          ("Sexual abuse", "Financial transactions");
        - heading with an editorial note glued on ("... Section catchline was not amended");
        - deadline event cut off ("after the later of-");
        - any chapter-name subject ("fair labor standards"): too broad to point to one
          section (judge pre-screen, M1 step 16)."""
        if kind == "chapter":
            return "chapter subject"        # too broad (judge, 2026-11-08; Mandar: drop all)
        if kind == "heading":
            ws = set(self._words(sub["h"]))
            if ws and ws <= PROCEDURAL:
                return "no topic word"
            if ws and sum(1 for o in self.head_words if ws < o) >= CONTAINED_MAX:
                return "inside other headings"
            if NOTE.search(sub["h"]):
                return "note in heading"
        if sub.get("anchor") and re.search(r"[-\u2014:]$", sub["anchor"].strip()):
            return "event cut off"
        return None

    def chapter(self, unit_id):
        return case_words(self.units[unit_id]["heading"])

    def _ladder(self, row, chapter_ok):
        h = key(row["heading"])
        c = core(row["heading"])
        if not c:
            return None, "empty heading"
        sid = row["section_id"]
        sub = {"s": lower_first(c), "h": c, "chapter": self.chapter(row["unit_id"])}
        generic = h in GENERIC or key(c) in GENERIC or len(c.split()) < MIN_WORDS
        if not generic and self.by_heading[key(c)] == {sid}:
            return "heading", sub
        if chapter_ok:
            return "chapter", sub
        return None, "not unique by heading or chapter"

    def subject(self, row):
        """(kind, subject dict) or (None, reason). kind: heading or chapter."""
        only = self.slot_sections[(row["unit_id"], row["slot"])] == {row["section_id"]}
        return self._ladder(row, only)

    def deadline_subject(self, row):
        a = row.get("anchor")
        if not a:
            return None, "no anchor"
        if row.get("fixed_date"):
            return None, "fixed date"
        if (len(a.split()) > ANCHOR_MAX_WORDS or ANCHOR_BAD.search(a)
                or a.split()[-1] in ANCHOR_END_BAD):
            return None, "anchor points elsewhere or is long"
        only = self.anchor_sections[(row["unit_id"], a)] == {row["section_id"]}
        kind, sub = self._ladder(row, only)
        if kind is None:
            return None, sub
        prep = PREP.get(row.get("anchor_prep"), row.get("anchor_prep") or "after")
        return kind, dict(sub, anchor=a, prep=prep)

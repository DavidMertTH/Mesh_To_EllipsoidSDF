"""Convert British spellings in the paper sources to American English (figures use American)."""
import re
from pathlib import Path
words = {
    "centre": "center", "centres": "centers", "centred": "centered", "colour": "color", "coloured": "colored",
    "colours": "colors", "neighbour": "neighbor", "neighbours": "neighbors", "neighbouring": "neighboring",
    "neighbourhood": "neighborhood", "favours": "favors", "favour": "favor", "behaviour": "behavior",
    "artefacts": "artifacts", "artefact": "artifact", "grey": "gray", "modelled": "modeled", "analyse": "analyze",
    "travelled": "traveled", "labelled": "labeled", "metre": "meter", "metres": "meters",
}
stems = r"(optimi|minimi|maximi|penali|normali|summari|emphasi|generali|parametri|regulari|characteri|initiali|stabili|anonymi|organi|visuali|discreti|utili|recogni|reali)"
pat_ise = re.compile(stems + r"s(e|es|ed|ing|ation|ations|er|ers)\b")
for p in sorted(Path("tex").glob("*.tex")):
    s = p.read_text(encoding="utf-8")
    t = pat_ise.sub(lambda m: m.group(1) + "z" + m.group(2), s)
    t = re.sub(r"\b(" + "|".join(map(re.escape, words)) + r")\b",
               lambda m: words[m.group(1)], t)
    t = re.sub(r"\b(" + "|".join(w.capitalize() for w in words) + r")\b",
               lambda m: words[m.group(1).lower()].capitalize(), t)
    if t != s:
        p.write_text(t, encoding="utf-8")
        print("updated", p.name)

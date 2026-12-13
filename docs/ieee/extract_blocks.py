"""Turn docs/Capstone_report_draft.md into ordered content blocks (JSON) for the IEEE Word builder."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
md = (ROOT / "docs" / "Capstone_report_draft.md").read_text()
md = re.sub(r"\A---\n.*?\n---\n", "", md, flags=re.S)           # front matter (title block is rebuilt)
md = md.split("\n---\n\n# Change log")[0]                        # drop the change log
def strip_marks(text):
    """Remove [ ... ]{.mark} wrappers, matching nested brackets (e.g. [[3]]{.mark})."""
    while True:
        end = text.find("]{.mark}")
        if end < 0:
            return text
        depth, start = 0, None
        for k in range(end, -1, -1):
            if text[k] == "]":
                depth += 1
            elif text[k] == "[":
                depth -= 1
                if depth == 0:
                    start = k
                    break
        text = text[:start] + text[start + 1:end] + text[end + len("]{.mark}"):]

md = strip_marks(md)                                             # accept highlighted edits
md = md.replace("\\$", "$")

def clean(t):
    t = re.sub(r"\[\*\(title written from the URL; check it against the article\)\*\]", "", t)
    return re.sub(r"\s+", " ", t).strip()

blocks, lines, i = [], md.split("\n"), 0
while i < len(lines):
    ln = lines[i]
    if not ln.strip():
        i += 1; continue
    if ln.startswith("> **How to read"):                         # draft notes: skip whole quote
        while i < len(lines) and lines[i].startswith(">"):
            i += 1
        continue
    if ln.startswith("> "):                                       # example explanation quotes
        buf = []
        while i < len(lines) and lines[i].startswith(">"):
            buf.append(lines[i][1:].strip()); i += 1
        paras = [clean(p) for p in "\n".join(buf).split("\n\n") if p.strip()]
        blocks.append({"t": "examples", "items": paras}); continue
    m = re.match(r"^(#{1,2}) (.*)", ln)
    if m:
        blocks.append({"t": "h1" if m.group(1) == "#" else "h2", "text": clean(m.group(2))}); i += 1; continue
    if ln.startswith("$$"):
        blocks.append({"t": "eq", "n": sum(b["t"] == "eq" for b in blocks) + 1}); i += 1; continue
    if ln.startswith("**[") or ln.startswith("**Table"):
        para = ln
        i += 1
        if ln.startswith("**["):
            blocks.append({"t": "note", "text": clean(para.strip("*"))}); continue
        cap = clean(re.sub(r"^\*\*Table \d+\.\*\*\s*", "", para))
        while i < len(lines) and not lines[i].startswith("|"):
            i += 1
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [clean(c) for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(cells)
            i += 1
        blocks.append({"t": "table", "caption": cap, "rows": rows}); continue
    if re.match(r"^- ", ln) or re.match(r"^\d+\. ", ln):
        kind = "ul" if ln.startswith("- ") else "ol"; items = []
        while i < len(lines) and (re.match(r"^- ", lines[i]) or re.match(r"^\d+\. ", lines[i])):
            items.append(clean(re.sub(r"^(- |\d+\. )", "", lines[i]))); i += 1
        blocks.append({"t": kind, "items": items}); continue
    buf = []
    while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||> |- |\d+\. |\$\$|\*\*\[)", lines[i]):
        buf.append(lines[i]); i += 1
    blocks.append({"t": "p", "text": clean(" ".join(buf))})

out = Path(__file__).with_name("blocks.json")
out.write_text(json.dumps(blocks, indent=1, ensure_ascii=False))
from collections import Counter
print(Counter(b["t"] for b in blocks), "->", out)

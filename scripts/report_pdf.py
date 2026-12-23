"""Build REPORT.pdf from REPORT.md with Typst (pip install typst).

Only covers the Markdown the report actually uses: # and ## headings, paragraphs, "- " lists,
pipe tables, **bold**, *italic*, `code` and [text](url).
"""
import re
from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parent.parent

try:
    # rendercv ships Source Sans 3, otherwise fall back to whatever is installed
    import rendercv_fonts
    FONTS = [str(Path(rendercv_fonts.__file__).parent)]
except ImportError:
    FONTS = []

PREAMBLE = r"""
#set page(paper: "a4", margin: (x: 1.8cm, y: 1.5cm), numbering: "1 / 1", number-align: center)
#set text(font: ("Source Sans 3", "Calibri", "Arial"), size: 9.6pt, lang: "en")
#set par(justify: false, leading: 0.52em, spacing: 0.75em)
#show heading.where(level: 1): it => block(below: 0.35em, text(size: 15pt, weight: "bold", fill: rgb(20, 40, 70), it.body))
#show heading.where(level: 2): it => block(above: 0.9em, below: 0.4em, text(size: 11pt, weight: "bold", fill: rgb(20, 40, 70), it.body))
#show link: set text(fill: rgb(20, 40, 70))
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { (bottom: 0.2pt + luma(200)) }, inset: (x: 4pt, y: 2.6pt))
#show table: set text(size: 8.4pt)
#show table: it => block(breakable: false, it)
#set list(spacing: 0.45em)
"""


INLINE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`|\[([^\]]+)\]\(([^)]+)\)")


def esc(s):
    return re.sub(r'([\\#$@<>\[\]~=_*`"])', r"\\\1", s)


def inline(s):
    out, pos = [], 0
    for m in INLINE.finditer(s):
        out.append(esc(s[pos:m.start()]))
        bold, italic, code, text, url = m.groups()
        if bold is not None:
            out.append(f"#strong[{inline(bold)}]")
        elif italic is not None:
            out.append(f"#emph[{inline(italic)}]")
        elif code is not None:
            code = code.replace("\\", "\\\\").replace('"', '\\"')
            out.append(f'#raw("{code}")')
        else:
            out.append(f'#link("{url}")[{inline(text)}]')
        pos = m.end()
    out.append(esc(s[pos:]))
    return "".join(out)


def table(lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    header, body = rows[0], rows[2:]  # rows[1] is the |---| line
    cols = ", ".join(["auto"] + ["1fr"] * (len(header) - 1))
    cells = [f"[#strong[{inline(c)}]]" for c in header]
    cells += [f"[{inline(c)}]" for row in body for c in row]
    return f"#table(columns: ({cols}), align: left,\n  " + ", ".join(cells) + ")\n"


def convert(md):
    out, para = [PREAMBLE], []
    lines = md.splitlines()

    def flush():
        if para:
            out.append(inline(" ".join(para)) + "\n")
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush()
            i += 1
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            out.append("=" * level + " " + inline(line.lstrip("#").strip()) + "\n")
            i += 1
        elif line.lstrip().startswith("|"):
            flush()
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table(block))
        elif line.startswith("- "):
            flush()
            item = [line[2:]]
            i += 1
            while i < len(lines) and lines[i].startswith("  "):  # wrapped list item
                item.append(lines[i].strip())
                i += 1
            out.append("- " + inline(" ".join(item)) + "\n")
        else:
            para.append(line.strip())
            i += 1
    flush()
    return "\n".join(out)


def main():
    typ = ROOT / "scripts" / "_report.typ"
    typ.write_text(convert((ROOT / "REPORT.md").read_text(encoding="utf-8")), encoding="utf-8")
    pdf = typst.compile(str(typ), font_paths=FONTS)
    (ROOT / "REPORT.pdf").write_bytes(pdf)
    print(f"REPORT.pdf, {len(pdf) / 1024:.0f} KB")


if __name__ == "__main__":
    main()

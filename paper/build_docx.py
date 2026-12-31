#!/usr/bin/env python3
"""Build paper/Same_Question_Different_Script.docx from paper/main.tex + paper/refs.bib.

Pure standard library (no python-docx, no pandoc): writes the OOXML package directly.
Supports exactly the LaTeX subset used by main.tex: sections/subsections/paragraphs,
itemize, quote, booktabs tables with captions and manual 4a/4b/5a/5b numbering,
inline math, \\citep/\\citet/\\citealp, \\ref/\\label, and the reference list from refs.bib.

Usage:  python paper/build_docx.py [--tex paper/main.tex] [--bib paper/refs.bib]
                                  [--out paper/Same_Question_Different_Script.docx]
"""
import argparse
import struct
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONTENT_TYPES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                 '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                 '<Default Extension="xml" ContentType="application/xml"/>'
                 '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                 '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                 '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
                 '</Types>')
ROOT_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
             '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
             '</Relationships>')
DOC_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
            '</Relationships>')
STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:rPrDefault>'
          '<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
          '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
          '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr></w:style>'
          '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>'
          '<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="120"/><w:outlineLvl w:val="2"/></w:pPr><w:rPr><w:b/><w:sz w:val="25"/><w:szCs w:val="25"/></w:rPr></w:style>'
          '<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:ind w:left="720"/></w:pPr></w:style>'
          '</w:styles>')
NUMBERING = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
             '<w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/>'
             '<w:lvlText w:val="\u2022"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>'
             '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>')
SECTPR = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
          '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>')


# ----------------------------------------------------------------------------- low-level helpers
def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def read_group(s, i):
    """s[i] must be '{'. Return (content, index_after_closing_brace)."""
    assert s[i] == "{", (i, s[i:i + 30])
    depth = 0
    j = i
    while j < len(s):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces near: " + s[i:i + 60])


def run_xml(text, b=False, i=False, mono=False, sup=False, sub=False, sz=None):
    props = ""
    if b:
        props += "<w:b/><w:bCs/>"
    if i:
        props += "<w:i/><w:iCs/>"
    if mono:
        props += '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>'
    if sz:
        props += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if sup:
        props += '<w:vertAlign w:val="superscript"/>'
    if sub:
        props += '<w:vertAlign w:val="subscript"/>'
    rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


def runs_xml(runs, sz=None, force_bold=False):
    out = ""
    for r in runs:
        if not r["text"]:
            continue
        out += run_xml(r["text"], b=r.get("b", False) or force_bold, i=r.get("i", False),
                       mono=r.get("mono", False), sup=r.get("sup", False), sub=r.get("sub", False), sz=sz)
    return out


# ----------------------------------------------------------------------------- refs.bib
def parse_bib(path):
    txt = path.read_text(encoding="utf-8")
    entries = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", txt, flags=re.S):
        kind, key, body = m.group(1), m.group(2).strip(), m.group(3)
        fields = {}
        for line in body.splitlines():
            fm = re.match(r'\s*(\w+)\s*=\s*[{"](.*)[""]\s*,?\s*$', line)
            if fm:
                fields[fm.group(1)] = fm.group(2).rstrip(",").strip()
        entries[key] = {"kind": kind, **fields}
    return entries


def _surname(field_first):
    """Surname of a single bib author token."""
    a = field_first.strip()
    if a.startswith("{") and a.endswith("}"):
        return a.strip("{}")
    if "," in a:
        return a.split(",")[0].strip()
    return a.split()[-1] if a.split() else a


def cite_label(entry):
    """(text, year) in author-year form: 'Faheem et al.' / 'McNemar' / 'Qwen Team' / 'zaltahir'."""
    raw = entry.get("author", "").strip()
    if raw.startswith("{") and raw.endswith("}") and " and " not in raw:
        name, year = raw[1:-1], entry.get("year", "n.d.")
        return name, year
    authors = raw.replace("{", "").replace("}", "")
    toks = [t.strip() for t in re.split(r"\s+and\s+", authors) if t.strip()]
    if not toks:
        name = entry.get("title", "?")
    elif len(toks) > 1 or toks[0] == "others":
        name = _surname(toks[0]) + " et al."
    else:
        name = _surname(toks[0])
    return name, entry.get("year", "n.d.")


def fmt_cite(cmd, arg, ctx):
    parts = []
    for k in [x.strip() for x in arg.split(",") if x.strip()]:
        if k not in ctx["bib"]:
            parts.append("??" + k)
            continue
        name, year = cite_label(ctx["bib"][k])
        if cmd == "citet":
            parts.append(f"{name} ({year})")
        else:
            parts.append(f"{name}, {year}")
    if cmd == "citet":
        return "; ".join(parts) if len(parts) > 1 else parts[0]
    joined = "; ".join(parts)
    return joined if cmd == "citealp" else f"({joined})"


def _initials(first):
    parts = [p for p in re.split(r"\s+", first.strip()) if p]
    return " ".join(p[0] + "." for p in parts if p and p[0].isalpha())


def format_authors(author_field):
    a = author_field.replace("{", "").replace("}", "").strip()
    toks = [t.strip() for t in re.split(r"\s+and\s+", a) if t.strip()]
    names = []
    etal = False
    for t in toks:
        if t == "others":
            etal = True
            break
        if "," in t:
            last, first = [x.strip() for x in t.split(",", 1)]
            names.append(f"{last}, {_initials(first)}" if first else last)
        else:
            names.append(t)
    if not names:
        return ""
    if etal:
        if len(names) == 1:
            return names[0] + " et al."
        return names[0] + " et al."
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + ", and " + names[-1]


def clean_title(t):
    return t.replace("{", "").replace("}", "")


def format_reference(key, e):
    authors = format_authors(e.get("author", "")) if "author" in e else ""
    year = e.get("year", "n.d.")
    title = clean_title(e.get("title", ""))
    head = f"{authors} ({year}). {title}."
    kind = e["kind"]
    if kind == "inproceedings":
        venue = clean_title(e.get("booktitle", ""))
        tail = venue
        if e.get("pages"):
            tail += f", {e['pages']}"
        return f"{head} {tail}.".replace("--", "–")
    if kind == "article":
        venue = clean_title(e.get("journal", ""))
        vol = e.get("volume", "")
        num = e.get("number", "")
        pages = e.get("pages", "")
        tail = venue
        if vol:
            tail += f", {vol}"
        if num:
            tail += f"({num})"
        if pages:
            tail += f", {pages}"
        return f"{head} {tail}.".replace("--", "–")
    if kind == "misc":
        hp = e.get("howpublished", "")
        hp = hp.replace("\\url{", "").replace("\\", "").replace("}", "").replace("--", "–")
        if e.get("eprint"):
            hp = f"arXiv:{e['eprint']}"
        return f"{head} {hp}."
    return head.replace("--", "–")


# ----------------------------------------------------------------------------- inline LaTeX -> runs
MATH_SYMS = {"times": "×", "kappa": "κ", "gg": "≫", "ge": "≥", "le": "≤", "to": "→",
             "dagger": "†", "ldots": "…", "dots": "…", "cdot": "·", "approx": "≈",
             "pm": "±", "neq": "≠", "sim": "∼"}
TEXT_SYMS = {"times": "×", "kappa": "κ", "gg": "≫", "ge": "≥", "le": "≤", "to": "→",
             "dagger": "†", "ldots": "…", "dots": "…", "item": ""}


def math_runs(s, style, out, sup=False, sub=False):
    def flush(buf):
        if buf:
            st = dict(style)
            st["sup"] = sup or style.get("sup", False)
            st["sub"] = sub or style.get("sub", False)
            out.append({"text": buf, **st})

    buf = ""
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([a-zA-Z]+)", s[i:])
            if m:
                cmd = m.group(1)
                i += m.end()
                if cmd in MATH_SYMS:
                    buf += MATH_SYMS[cmd]
                continue
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if nxt in ",;: ":
                i += 2
                buf += " "
            elif nxt in "%&_#{}":
                buf += nxt
                i += 2
            else:
                i += 2
        elif c in "^_":
            flush(buf)
            buf = ""
            i += 1
            if i < len(s) and s[i] == "{":
                arg, i = read_group(s, i)
            else:
                arg = s[i] if i < len(s) else ""
                i += 1
            math_runs(arg.replace("\\,", ""), style, out, sup=(c == "^"), sub=(c == "_"))
        elif c == "{":
            arg, i = read_group(s, i)
            flush(buf)
            buf = ""
            math_runs(arg, style, out, sup, sub)
        elif c == "}":
            i += 1
        else:
            buf += c
            i += 1
    flush(buf)


def parse_inline(s, ctx, style=None, out=None):
    style = style or {}
    out = out if out is not None else []
    buf = ""

    def flush():
        nonlocal buf
        if buf:
            out.append({"text": buf, **style})
            buf = ""

    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([a-zA-Z]+)\*?", s[i:])
            if m:
                cmd = m.group(1)
                j = i + m.end()
                if cmd in ("emph", "textit", "textbf", "texttt", "textsc", "textrm"):
                    k = j
                    while k < len(s) and s[k] in " \n":
                        k += 1
                    if k < len(s) and s[k] == "{":
                        arg, j2 = read_group(s, k)
                        st = dict(style)
                        if cmd in ("emph", "textit"):
                            st["i"] = True
                        elif cmd == "textbf":
                            st["b"] = True
                        elif cmd == "texttt":
                            st["mono"] = True
                        flush()
                        parse_inline(arg, ctx, st, out)
                        i = j2
                        continue
                    i = j
                    continue
                if cmd == "url":  # links were getting eaten in the word file
                    arg, j2 = read_group(s, j)
                    flush()
                    out.append({"text": arg.replace("\\_", "_"), **style, "mono": True})
                    i = j2
                    continue
                if cmd in ("UR", "RM", "EN"):
                    flush()
                    out.append({"text": cmd, **style})
                    k = j
                    if k < len(s) and s[k] == "{":
                        k += 1
                    i = k
                    continue
                if cmd in ("citep", "citet", "citealp"):
                    k = j
                    while k < len(s) and s[k] in " \n":
                        k += 1
                    arg, j2 = read_group(s, k)
                    flush()
                    out.append({"text": fmt_cite(cmd, arg, ctx), **style})
                    i = j2
                    continue
                if cmd == "ref":
                    k = j
                    while k < len(s) and s[k] in " \n":
                        k += 1
                    arg, j2 = read_group(s, k)
                    flush()
                    out.append({"text": ctx["labels"].get(arg, "??"), **style})
                    i = j2
                    continue
                if cmd == "label":
                    k = j
                    while k < len(s) and s[k] in " \n":
                        k += 1
                    if k < len(s) and s[k] == "{":
                        _, j2 = read_group(s, k)
                        i = j2
                        continue
                    i = j
                    continue
                if cmd in TEXT_SYMS:
                    flush()
                    out.append({"text": TEXT_SYMS[cmd], **style})
                    i = j
                    continue
                # unknown command: drop it and an argument group if present
                k = j
                while k < len(s) and s[k] in " \n":
                    k += 1
                if k < len(s) and s[k] == "{":
                    _, j2 = read_group(s, k)
                    i = j2
                else:
                    i = j
                continue
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if nxt in ",;: ":
                buf += " "
                i += 2
            elif nxt == "\\":
                buf += " "
                i += 2
                m2 = re.match(r"\[[^\]]*\]", s[i:])
                if m2:
                    i += m2.end()
            elif nxt in "%&_#{}":
                buf += nxt
                i += 2
            else:
                i += 2
        elif c == "$":
            j = s.find("$", i + 1)
            if j == -1:
                buf += c
                i += 1
                continue
            flush()
            math_runs(s[i + 1:j], style, out)
            i = j + 1
        elif c == "{":
            arg, j2 = read_group(s, i)
            flush()
            parse_inline(arg, ctx, style, out)
            i = j2
        elif c == "}":
            i += 1
        elif c == "~":
            buf += " "
            i += 1
        elif c == "`":
            if s[i:i + 2] == "``":
                buf += "“"
                i += 2
            else:
                buf += "‘"
                i += 1
        elif c == "'":
            if s[i:i + 2] == "''":
                buf += "”"
                i += 2
            else:
                buf += "’"
                i += 1
        elif c == "-" and s[i:i + 2] == "--":
            if s[i:i + 3] == "---":
                buf += "—"
                i += 3
            else:
                buf += "–"
                i += 2
        elif c == "\n":
            buf += " "
            i += 1
        else:
            buf += c
            i += 1
    flush()
    # collapse double spaces inside runs
    for r in out:
        r["text"] = re.sub(r" {2,}", " ", r["text"])
    return out


# ----------------------------------------------------------------------------- document model
STOP_LINE = re.compile(
    r"\n(?=[ \t]*\\(?:section|subsection|paragraph|begin|end|bibliography|appendix|label|maketitle"
    r"|setcounter|renewcommand|small|normalsize|centering|footnotesize)\b)")


def find_end_env(s, i, env):
    pat = "\\end{" + env + "}"
    j = s.find(pat, i)
    if j == -1:
        raise ValueError("no end for " + env)
    return j, j + len(pat)


def prepass(body, ctx):
    """Collect \\label -> number mappings and table numbers."""
    labels, tnumbers = {}, {}
    sec = sub = 0
    app = False
    appsec = 0
    tcount = 0
    fcount = 0
    next_t = None
    i = 0
    while i < len(body):
        cands = []
        for key in ("\\section{", "\\subsection{", "\\appendix", "\\begin{table", "\\begin{figure", "\\setcounter{table}"):
            k = body.find(key, i)
            if k != -1:
                cands.append((k, key))
        if not cands:
            break
        k, key = min(cands)
        if key == "\\section{":
            title, j = read_group(body, k + len("\\section"))
            if app:
                appsec += 1
                num = chr(ord("A") + appsec - 1)
                sub = 0
            else:
                sec += 1
                num = str(sec)
                sub = 0
            i = j
            m = re.match(r"\s*\\label\{([^}]*)\}", body[i:])
            if m:
                labels[m.group(1)] = num
                i += m.end()
            else:
                k2 = body.find("\\label{", i)
                if k2 != -1 and body[i:k2].strip() == "":
                    # label on a later line right after the section
                    pass
            # also catch a label on the next line
            m2 = re.match(r"\s*", body[i:])
            seg = body[i:i + 80]
            mm = re.match(r"\s*\\label\{([^}]*)\}", seg)
            if mm:
                labels[mm.group(1)] = num
                i += mm.end()
        elif key == "\\subsection{":
            title, j = read_group(body, k + len("\\subsection"))
            sub += 1
            num = f"{sec}.{sub}"
            i = j
            mm = re.match(r"\s*\\label\{([^}]*)\}", body[i:i + 80])
            if mm:
                labels[mm.group(1)] = num
                i += mm.end()
        elif key == "\\appendix":
            app = True
            i = k + len("\\appendix")
        elif key == "\\setcounter{table}":
            arg, j = read_group(body, k + len("\\setcounter"))
            m = re.search(r"\{(\d+)\}", body[k + len("\\setcounter"):j + 12])
            if m:
                tcount = int(m.group(1))
            i = j
        elif key == "\\begin{figure":
            j = body.find("}", k)
            env = body[k + len("\\begin{"):j]
            end, i = find_end_env(body, k, env)
            fblock = body[k:end]
            fcount += 1
            lm = re.search(r"\\label\{([^}]*)\}", fblock)
            if lm:
                labels[lm.group(1)] = str(fcount)
        elif key == "\\begin{table":
            j = body.find("}", k)
            env = body[k + len("\\begin{"):j]
            end, i = find_end_env(body, k, env)
            block = body[k:end]
            pos = 0
            tval = None
            label_key = None
            while True:
                m = re.search(r"\\setcounter\{table\}\{(\d+)\}|\\renewcommand\{\\thetable\}\{([^}]*)\}"
                              r"|\\caption\{|\\label\{", block[pos:])
                if not m:
                    break
                abs_pos = pos + m.start()
                tok = m.group(0)
                if tok.startswith("\\setcounter"):
                    tcount = int(m.group(1))
                    pos = pos + m.end()
                elif tok.startswith("\\renewcommand"):
                    next_t = m.group(2)
                    pos = pos + m.end()
                elif tok == "\\caption{":
                    tcount += 1
                    tval = next_t if next_t else str(tcount)
                    next_t = None
                    pos = abs_pos  # label may follow caption
                    pos = pos + len("\\caption")
                else:  # \label{
                    arg, j2 = read_group(block, abs_pos + len("\\label"))
                    label_key = arg
                    labels[arg] = tval if tval else str(tcount)
                    tnumbers[arg] = labels[arg]
                    pos = j2
    ctx["labels"] = labels
    ctx["tnumbers"] = tnumbers


def p_xml(runs, style=None, sz=None, bold=False, indent=None, num=False, spacing_after=None):
    ppr = ""
    if style:
        ppr += f'<w:pStyle w:val="{style}"/>'
    if num:
        ppr += '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
    sp = ""
    if spacing_after is not None:
        sp += f'<w:spacing w:after="{spacing_after}"'
        sp += '/>'
    if indent is not None:
        sp = sp[:-2] + f' w:ind w:left="{indent}" w:right="{indent}"/>' if sp else f'<w:ind w:left="{indent}" w:right="{indent}"/>'
    ppr += sp
    ppr = f"<w:pPr>{ppr}</w:pPr>" if ppr else ""
    return f"<w:p>{ppr}{runs_xml(runs, sz=sz, force_bold=bold)}</w:p>"


def para_from_text(text, ctx, style=None, sz=None, bold=False, indent=None, num=False):
    return p_xml(parse_inline(text.strip(), ctx), style=style, sz=sz, bold=bold, indent=indent, num=num)


def col_widths(ncols, spec):
    total = 9360
    weights = None
    m = re.findall(r"p\{([\d.]+)cm\}", spec or "")
    if len(m) == ncols:
        weights = [float(x) for x in m]
    else:
        first = re.match(r"\s*([lcr])", spec or "")
        if first and ncols >= 4:
            weights = [0.9] + [1.0] * (ncols - 1)
    if not weights:
        weights = [1.0] * ncols
    s = sum(weights)
    ws = [int(total * w / s) for w in weights]
    ws[-1] = total - sum(ws[:-1])
    return ws


def parse_rows(tab):
    tab = tab.replace("\\toprule", "").replace("\\bottomrule", "")
    tab = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", tab)
    if "\\midrule" in tab:
        before, after = tab.split("\\midrule", 1)
    else:
        before, after = "", tab

    def cell_rows(seg):
        rows = []
        for piece in re.split(r"\\\\", seg):
            piece = piece.strip()
            if not piece or "&" not in piece:
                continue
            cells = [c.strip() for c in piece.split("&")]
            out = []
            for c in cells:
                mm = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", c, flags=re.S)
                if mm:
                    n = int(mm.group(1))
                    out.append(mm.group(2).strip())
                    out.extend([""] * (n - 1))
                else:
                    out.append(c)
            rows.append(out)
        return rows

    head = cell_rows(before)
    rest = cell_rows(after)
    all_rows = head + rest
    ncols = max(len(r) for r in all_rows)
    for r in all_rows:
        r.extend([""] * (ncols - len(r)))
    return head, rest, ncols


def table_xml(rows, n_header, widths, ctx, sz=17):
    total = sum(widths)
    x = [f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:tblBorders>'
         '<w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
         '<w:left w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
         '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
         '<w:right w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
         '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
         '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
         '</w:tblBorders><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>']
    x.append("".join(f'<w:gridCol w:w="{w}"/>' for w in widths))
    x.append("</w:tblGrid>")
    for ri, row in enumerate(rows):
        is_head = ri < n_header
        trpr = "<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" if is_head else "<w:trPr><w:cantSplit/></w:trPr>"
        x.append(f"<w:tr>{trpr}")
        for ci, cell in enumerate(row):
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if is_head else ""
            runs = parse_inline(cell, ctx, style={"b": True} if is_head else {})
            x.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[ci]}" w:type="dxa"/>{shade}</w:tcPr>'
                     f'<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
                     f'{runs_xml(runs, sz=sz)}</w:p></w:tc>')
        x.append("</w:tr>")
    x.append("</w:tbl>")
    return "".join(x)


def table_block(block, ctx, key):
    tval = ctx["tnumbers"].get(key, "?") if key else "?"
    ci = block.find("\\caption{")
    cap = ""
    if ci != -1:
        cap, _ = read_group(block, ci + len("\\caption"))
    tm = re.search(r"\\begin\{tabular\}\{", block)
    spec, j = read_group(block, tm.end() - 1)
    tstart = j
    tend = block.find("\\end{tabular}", tstart)
    tab = block[tstart:tend]
    head, rest, ncols = parse_rows(tab)
    rows = head + rest
    sz = 17 if ncols >= 6 else 18
    widths = col_widths(ncols, spec)
    xml = table_xml(rows, len(head), widths, ctx, sz=sz)
    cap_runs = [{"text": f"Table {tval}: ", "b": True}] + parse_inline(re.sub(r"\s+", " ", cap).strip(), ctx)
    xml += p_xml(cap_runs, sz=18)
    return xml


def png_size(path):
    with open(path, "rb") as f:
        d = f.read(24)
    return struct.unpack(">II", d[16:24])


def figure_block(block, ctx):
    m = re.search(r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]*)\}", block)
    name = Path(m.group(2)).stem
    png = ROOT / "paper" / "figures" / (name + ".png")
    wide = "textwidth" in (m.group(1) or "")
    width_in = 6.2 if wide else 3.1
    wpx, hpx = png_size(png)
    cx = int(width_in * 914400)
    cy = int(cx * hpx / wpx)
    n = len(ctx["media"]) + 1
    rid = f"rIdFig{n}"
    ctx["media"].append((rid, f"media/{name}.png", png))
    pic = ('<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
           f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="{name}"/>'
           '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
           '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
           '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
           f'<pic:nvPicPr><pic:cNvPr id="{n}" name="{name}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
           f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
           f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
           '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
    lm = re.search(r"\\label\{([^}]*)\}", block)
    num = ctx["labels"].get(lm.group(1), "?") if lm else "?"
    ci = block.find("\\caption{")
    cap = read_group(block, ci + len("\\caption"))[0] if ci != -1 else ""
    cap_runs = [{"text": f"Figure {num}: ", "b": True}] + parse_inline(re.sub(r"\s+", " ", cap).strip(), ctx)
    return pic + p_xml(cap_runs, sz=18)


def parse_body(body, ctx):
    out = []
    i = 0
    n = len(body)
    skip_cmds = ("\\small", "\\normalsize", "\\centering", "\\footnotesize", "\\maketitle")
    while i < n:
        while i < n and body[i] in "\n\r\t ":
            i += 1
        if i >= n:
            break
        if body.startswith("\\begin{abstract}", i):
            end, j = find_end_env(body, i, "abstract")
            txt = body[i + len("\\begin{abstract}"):body.find("\\end{abstract}", i)]
            out.append(p_xml([{"text": "Abstract"}], style="Heading2"))
            out.append(para_from_text(txt, ctx))
            i = j
        elif body.startswith("\\begin{table", i):
            j0 = body.find("}", i)
            env = body[i + len("\\begin{"):j0]
            end, i2 = find_end_env(body, i, env)
            block = body[i:end]
            lm = re.search(r"\\label\{([^}]*)\}", block)
            key = lm.group(1) if lm else None
            out.append(table_block(block, ctx, key))
            i = i2
        elif body.startswith("\\begin{figure", i):
            j0 = body.find("}", i)
            env = body[i + len("\\begin{"):j0]
            end, i2 = find_end_env(body, i, env)
            out.append(figure_block(body[i:end], ctx))
            i = i2
        elif body.startswith("\\begin{itemize}", i):
            e = body.find("\\end{itemize}", i)
            inner = body[i + len("\\begin{itemize}"):e]
            for it in inner.split("\\item")[1:]:
                out.append(para_from_text(it, ctx, style="ListParagraph", num=True))
            i = e + len("\\end{itemize}")
        elif body.startswith("\\begin{quote}", i):
            e = body.find("\\end{quote}", i)
            inner = body[i + len("\\begin{quote}"):e]
            for piece in re.split(r"\\\\", inner):
                piece = re.sub(r"^\s*\[\d+pt\]", "", piece)
                piece = piece.strip()
                if not piece:
                    continue
                out.append(para_from_text(piece, ctx, sz=19, indent=720))
            i = e + len("\\end{quote}")
        elif body.startswith("\\section{", i):
            title, j = read_group(body, i + len("\\section"))
            num = ctx["secnum"](title)
            t_runs = [{"text": f"{num}. ", "b": False}] + parse_inline(title, ctx)
            out.append(p_xml(t_runs, style="Heading2"))
            i = j
            mm = re.match(r"\s*\\label\{([^}]*)\}", body[i:i + 100])
            if mm:
                i += mm.end()
        elif body.startswith("\\subsection{", i):
            title, j = read_group(body, i + len("\\subsection"))
            num = ctx["subsecnum"](title)
            out.append(p_xml([{"text": f"{num}. "}] + parse_inline(title, ctx), style="Heading3"))
            i = j
            mm = re.match(r"\s*\\label\{([^}]*)\}", body[i:i + 100])
            if mm:
                i += mm.end()
        elif body.startswith("\\paragraph{", i):
            head, j = read_group(body, i + len("\\paragraph"))
            # paragraph text runs until blank line or a block command at line start
            rest = body[j:]
            m = re.search(r"\n[ \t]*\n|\n(?=[ \t]*\\(?:section|subsection|paragraph|begin|end|bibliography|appendix)\b)", rest)
            k = m.start() if m else len(rest)
            txt = rest[:k]
            head_runs = parse_inline(head, ctx, style={"b": True})
            body_runs = parse_inline(txt.strip(), ctx)
            out.append(p_xml(head_runs + [{"text": " "}] + body_runs))
            i = j + k
        elif body.startswith("\\bibliography{", i):
            arg, j = read_group(body, i + len("\\bibliography"))
            out.append(p_xml([{"text": "References"}], style="Heading2"))
            cited = ctx["cited_order"]
            keys = sorted(set(cited), key=lambda k: (cite_label(ctx["bib"][k])[0], ctx["bib"][k].get("year", "")))
            for k in keys:
                txt = format_reference(k, ctx["bib"][k])
                out.append(p_xml([{"text": txt}], sz=20, indent=None))
            i = j
        elif body.startswith("\\appendix", i):
            i += len("\\appendix")
        elif body.startswith("\\label{", i):
            _, j = read_group(body, i + len("\\label"))
            i = j
        elif body.startswith("\\setcounter{", i):
            _, j = read_group(body, i + len("\\setcounter"))
            m = re.match(r"\{[^}]*\}", body[j:])
            i = j + (m.end() if m else 0)
        elif body.startswith("\\renewcommand{", i):
            _, j = read_group(body, i + len("\\renewcommand"))
            m = re.match(r"\{[^}]*\}", body[j:])
            i = j + (m.end() if m else 0)
        elif body.startswith("\\setlength{", i):
            _, j = read_group(body, i + len("\\setlength"))
            m = re.match(r"\{[^}]*\}", body[j:])
            i = j + (m.end() if m else 0)
        elif any(body.startswith(c, i) and (i + len(c) >= n or not body[i + len(c)].isalpha()) for c in skip_cmds):
            for c in skip_cmds:
                if body.startswith(c, i) and (i + len(c) >= n or not body[i + len(c)].isalpha()):
                    i += len(c)
                    break
        elif body.startswith("\\begin{document}", i) or body.startswith("\\end{document}", i):
            i = body.find("}", i) + 1
        else:
            # plain paragraph: read until blank line or a block-level command at line start
            rest = body[i:]
            m = re.search(r"\n[ \t]*\n|\n(?=[ \t]*\\(?:section|subsection|paragraph|begin|end|bibliography|appendix"
                          r"|label|maketitle|setcounter|renewcommand|small|normalsize|centering|footnotesize)\b)", rest)
            k = m.start() if m else len(rest)
            txt = rest[:k].strip()
            if txt:
                txt = re.sub(r"\s+", " ", txt)
                st = {"b": True} if (txt.endswith(":") and len(txt) < 80) else None
                runs = parse_inline(txt, ctx, style=st)
                out.append(p_xml(runs))
            i = i + k
    return "".join(out)


def build(tex_path, bib_path, out_path):
    tex = tex_path.read_text(encoding="utf-8")
    # strip comments
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    bib = parse_bib(bib_path)

    title, _ = read_group(tex, tex.find("\\title{") + len("\\title"))
    auth_start = tex.find("\\author{") + len("\\author")
    author_raw, _ = read_group(tex, auth_start)
    body_start = tex.find("\\begin{document}") + len("\\begin{document}")
    body_end = tex.find("\\end{document}")
    body = tex[body_start:body_end]
    body = body.replace("\\maketitle", "", 1)

    # order of citation appearance
    cited_order = []
    for m in re.finditer(r"\\cite[pt]?alp?\{([^}]*)\}|\\cite[pt]\{([^}]*)\}", body):
        for k in (m.group(1) or m.group(2)).split(","):
            k = k.strip()
            if k and k in bib and k not in cited_order:
                cited_order.append(k)

    # numbering closures
    state = {"sec": 0, "sub": 0, "app": False, "appsec": 0}

    def secnum(title):
        if state["app"]:
            state["appsec"] += 1
            state["sub"] = 0
            return "Appendix " + chr(ord("A") + state["appsec"] - 1)
        state["sec"] += 1
        state["sub"] = 0
        return str(state["sec"])

    def subsecnum(title):
        state["sub"] += 1
        if state["app"]:
            return f"{chr(ord('A') + state['appsec'] - 1)}.{state['sub']}"
        return f"{state['sec']}.{state['sub']}"

    ctx = {"bib": bib, "labels": {}, "tnumbers": {}, "media": [], "cited_order": cited_order,
           "secnum": secnum, "subsecnum": subsecnum}
    prepass(body, ctx)
    # the real render walk sees \appendix too: emulate by splitting body at \appendix
    app_at = body.find("\\appendix")
    if app_at != -1:
        ctx["secnum"]("__appendix__")  # toggles via state below
        # set app flag through a dedicated step instead
    state["app"] = False
    state["sec"] = 0
    state["sub"] = 0
    state["appsec"] = 0

    main_part = body if app_at == -1 else body[:app_at]
    app_part = "" if app_at == -1 else body[app_at + len("\\appendix"):]

    xml_parts = []
    # title block
    xml_parts.append(p_xml(parse_inline(title.strip(), ctx), style="Heading1"))
    lines = [x.strip() for x in author_raw.split("\\\\") if x.strip()]
    for li, ln in enumerate(lines):
        runs = parse_inline(ln, ctx, style={"b": True} if li == 0 else {})
        xml_parts.append(p_xml(runs, sz=24 if li == 0 else 22))

    xml_parts.append(parse_body(main_part, ctx))
    if app_part:
        state["app"] = True
        xml_parts.append(parse_body(app_part, ctx))
        state["app"] = False

    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
           '<w:body>' + "".join(xml_parts) + SECTPR + '</w:body></w:document>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        ct = CONTENT_TYPES.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"', 1)
        rels = DOC_RELS.replace("</Relationships>", "".join(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{tgt}"/>'
            for rid, tgt, _ in ctx["media"]) + "</Relationships>")
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("word/_rels/document.xml.rels", rels)
        for rid, tgt, png in ctx["media"]:
            z.write(png, "word/" + tgt)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/numbering.xml", NUMBERING)
        z.writestr("word/document.xml", doc)
    return out_path, doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=str(ROOT / "paper" / "main.tex"))
    ap.add_argument("--bib", default=str(ROOT / "paper" / "refs.bib"))
    ap.add_argument("--out", default=str(ROOT / "paper" / "Same_Question_Different_Script.docx"))
    args = ap.parse_args()
    p, doc = build(Path(args.tex), Path(args.bib), Path(args.out))
    print(f"wrote {p} ({p.stat().st_size} bytes, {doc.count('<w:tbl>')} tables, {doc.count('<w:p>') + doc.count('<w:p ')} paragraphs)")


if __name__ == "__main__":
    main()

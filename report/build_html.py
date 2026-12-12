"""Build a self-contained HTML version of a report from its LaTeX source.

    python report/build_html.py report/report.tex        -> report/report.html
    python report/build_html.py report/report_zh.tex     -> report/report_zh.html

One file, no network: figures are inlined as SVG, equations are MathML. Needs pandoc (3.x), pdftocairo and
a LaTeX installation (for the timeline drawing). The LaTeX source stays the single source of the text; this
script only rewrites the few constructs pandoc does not understand (TikZ, algorithms, equation numbers,
the Finding box) before handing it to pandoc.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def plain_table(text: str) -> str:
    """The PDF tables use colour commands that pandoc does not know. Remove them and turn the
    `% toprule` style comments written next to them back into the rules pandoc reads the header from."""
    text = re.sub(r"\\rowcolors\{\d+\}\{\w*\}\{\w*\}\n?", "", text)
    text = re.sub(r"\\rowcolor\{\w+\} ?", "", text)
    text = re.sub(r"\\arrayrulecolor\{\w+\}", "", text)
    text = re.sub(r"\\cmidrule(\([lr]+\))?\{[^}]*\}", "", text)
    text = re.sub(r"(?m)^% (toprule|midrule|bottomrule)$", r"\\\1", text)
    return macro_arg(text, "hd", lambda a: a)


CSS = """
:root { --ink:#172949; --soft:#52627b; --line:#cbd8df; --band:#eef5f5; --accent:#066e71; }
* { box-sizing: border-box; }
html { font-size: 17px; -webkit-text-size-adjust: 100%; }
body { margin: 0; color: var(--ink); background: #fff; line-height: 1.6;
  font-family: SERIF; }
main { max-width: 820px; margin: 0 auto; padding: 56px 24px 96px; }
header.top { margin-bottom: 28px; }
header.top .kicker { font: 700 0.72rem/1 SERIF; letter-spacing: 0.06em; text-transform: uppercase; color: var(--accent); margin: 0 0 14px; padding-bottom: 10px; border-bottom: 1px solid var(--line); }
header.top h1 { font: 700 2.15rem/1.18 SERIF; margin: 0 0 8px; }
header.top .subtitle { font-size: 1.02rem; font-weight: 700; margin: 0 0 12px; }
header.top .authors { color: var(--soft); font-size: 0.9rem; margin: 0; }
header.top .affil, header.top .date { color: var(--soft); font-size: 0.9rem; margin: 2px 0 0; }
.abstractbox { margin: 26px 0 10px; }
.abstractbox p { margin: 0; }
.abstractbox p:first-child { font: 700 1.3rem/1.25 SERIF; margin-bottom: 10px; }
h1, h2, h3 { font-family: SERIF; line-height: 1.25; }
main h1 { font-size: 1.45rem; margin: 2.2em 0 0.6em; }
main h2 { font-size: 1.08rem; margin: 2em 0 0.4em; }
.header-section-number { margin-right: 0.45em; }
p { margin: 0.7em 0; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
nav#TOC { font-family: -apple-system, "Helvetica Neue", "PingFang SC", Arial, sans-serif; font-size: 0.86rem; border: 1px solid var(--line); border-radius: 10px; padding: 14px 20px; margin: 24px 0; }
nav#TOC ul { list-style: none; margin: 0; padding-left: 0; columns: 2; column-gap: 32px; }
nav#TOC ul ul { columns: 1; padding-left: 1.2em; color: var(--soft); }
nav#TOC li { margin: 3px 0; break-inside: avoid; }
nav#TOC a { color: inherit; }
.toc-section-number { color: var(--accent); margin-right: 0.5em; }
figure { margin: 1.8em 0; }
figure img, figure svg { display: block; max-width: 100%; height: auto; margin: 0 auto; }
figure { display: flex; flex-direction: column; }
figure figcaption { order: -1; }
figcaption, caption { font-size: 0.86rem; color: var(--ink); text-align: left; line-height: 1.45; margin-bottom: 8px; caption-side: top; }
.tablewrap { overflow-x: auto; margin: 1.6em 0; }
table:has(tr > :nth-child(9)) { font-size: 0.7rem; }
table:has(tr > :nth-child(9)) th, table:has(tr > :nth-child(9)) td { padding: 4px 4px; }
table { border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums; margin: 0 auto; min-width: 60%;
  font-family: -apple-system, "Helvetica Neue", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif; }
thead th { background: var(--ink); color: #fff; font-weight: 700; }
tbody tr:nth-child(odd) td { background: var(--band); }
th, td { padding: 5px 9px; vertical-align: top; white-space: nowrap; }
td:first-child, th:first-child { white-space: normal; }
.finding { background: var(--band); border-left: 3px solid var(--accent); padding: 12px 18px; margin: 1.4em 0; }
.finding p { margin: 0; }
.algobox { background: var(--band); margin: 1.8em 0; padding: 8px 16px 10px; font-size: 0.9rem; }
.algobox > p:first-child { border-bottom: 1px solid var(--line); padding-bottom: 6px; margin: 4px 0 6px; }
.algobox ol { margin: 2px 0; padding-left: 2em; }
.algobox li { margin: 2px 0; }
.algobox em { color: var(--soft); }
span.eq { display: flex; align-items: center; margin: 0.9em 0; }
span.eq > math { flex: 1; min-width: 0; }
span.eq > span.eqno { color: var(--soft); padding-left: 12px; font-size: 0.9rem; }
math[display="block"] { overflow-x: auto; overflow-y: hidden; max-width: 100%; }
math { font-size: 1.04em; }
.csl-entry { font-size: 0.88rem; margin: 0.5em 0; padding-left: 1.6em; text-indent: -1.6em; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86em; }
@media (max-width: 640px) { html { font-size: 16px; } main { padding: 28px 16px 64px; } nav#TOC ul { columns: 1; } }
@media print { main { max-width: none; padding: 0; } nav#TOC { display: none; } }
"""


def balanced(s: str, start: int) -> int:
    """Index just past the brace group that opens at s[start] == '{'."""
    depth = 0
    for i in range(start, len(s)):
        depth += (s[i] == "{") - (s[i] == "}")
        if depth == 0:
            return i + 1
    raise ValueError("unbalanced braces")


def macro_arg(s: str, name: str, fn) -> str:
    """Replace every \\name{arg} by fn(arg), with brace matching."""
    out, i, key = [], 0, "\\" + name + "{"
    while (j := s.find(key, i)) >= 0:
        end = balanced(s, j + len(key) - 1)
        out += [s[i:j], fn(s[j + len(key) : end - 1])]
        i = end
    return "".join(out) + s[i:]


def algorithm_to_list(body: str, number: int, word: str) -> str:
    caption = re.search(r"\\caption\{(.*?)\}\\label", body, re.S).group(1)
    lines = re.search(r"\\begin\{algorithmic\}\[1\](.*?)\\end\{algorithmic\}", body, re.S).group(1)
    comment = lambda t: macro_arg(t, "Comment", lambda c: f"~~\\emph{{▷ {c}}}")  # noqa: E731
    out, pre, post = ["\\begin{enumerate}"], "", ""
    for raw in re.split(r"\n(?=\s*\\(?:Require|Ensure|For|EndFor|State)\b)", lines.strip()):
        ln = " ".join(raw.split())
        if ln.startswith("\\Require"):
            pre = (
                "\\textbf{"
                + ("输入：" if word == "算法" else "Input:")
                + "} "
                + ln[len("\\Require") :].strip()
            )
        elif ln.startswith("\\Ensure"):
            post = (
                "\\textbf{"
                + ("输出：" if word == "算法" else "Output:")
                + "} "
                + ln[len("\\Ensure") :].strip()
            )
        elif ln.startswith("\\For"):
            cond = ln[balanced(ln, 4) :]
            out.append(
                f"\\item \\textbf{{for}} {ln[5 : balanced(ln, 4) - 1]} \\textbf{{do}}{comment(cond)}\n\\begin{{enumerate}}"
            )
        elif ln.startswith("\\EndFor"):
            out.append("\\end{enumerate}")
        elif ln.startswith("\\State"):
            out.append("\\item " + comment(ln[len("\\State") :].strip()))
    out.append("\\end{enumerate}")
    return (
        f"\\begin{{algobox}}\n\\textbf{{{word} {number}.}} {caption}\n\n{pre}\n\n"
        + "\n".join(out)
        + f"\n\n{post}\n\\end{{algobox}}"
    )


def run(cmd: list[str], cwd: Path) -> None:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{' '.join(cmd[:2])} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")


def main() -> None:
    src = Path(sys.argv[1]).resolve()
    here, zh = src.parent, src.stem.endswith("_zh")
    tex = src.read_text()
    # number macros written by build_report.py (costnums.tex): expand them here, since pandoc does
    # not expand macros inside math
    for m in re.finditer(r"\\input\{(tables(?:_zh)?/costnums)\}", tex):
        macros = dict(
            re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (here / f"{m.group(1)}.tex").read_text())
        )
        tex = tex.replace(m.group(0), "")
        tex = re.sub(
            r"\\([A-Za-z]+)(?![A-Za-z])", lambda x, mac=macros: mac.get(x.group(1), x.group(0)), tex
        )
    pre, body = tex.split("\\begin{document}", 1)
    figdir = re.search(r"\\graphicspath\{\{(.*?)/\}\}", pre).group(1)
    tmp = Path(tempfile.mkdtemp())

    # title block
    title = re.search(
        r"\\textbf\{(.*?)\}", re.search(r"\\title\{(.*?)\n\\author", pre, re.S).group(1), re.S
    ).group(1)
    subtitle = re.search(r"\\large (.*?)\}\s*\\author", pre, re.S).group(1).strip()
    authors = (
        re.search(r"\\author\{(.*?)\\\\", pre, re.S)
        .group(1)
        .replace("\\qquad", " &nbsp;·&nbsp; ")
        .strip()
    )
    affil = (
        re.search(r"\{\\small (.*?)\}\}\s*\\date", pre, re.S)
        .group(1)
        .replace("\\quad\\textbullet\\quad", "·")
        .replace("\\quad", " ")
    )
    date = re.search(r"\\date\{\\small (.*?)\}", pre, re.S).group(1)
    (tmp / "before.html").write_text(
        f'<header class="top"><p class="kicker">MFE 230P &nbsp;/&nbsp; {"课程项目" if zh else "Final project"}</p><h1>{title}</h1><p class="subtitle">{subtitle}</p><p class="authors">{authors}</p>'
        f'<p class="affil">{affil}</p><p class="date">{date}</p></header>'
    )

    # \resizebox{w}{h}{X} -> X: the HTML page sizes tables and figures itself
    while (k := body.find("\\resizebox{")) >= 0:
        i, depth, args = k + len("\\resizebox"), 0, []
        for _ in range(3):
            j = i
            for j in range(i, len(body)):
                depth += {"{": 1, "}": -1}.get(body[j], 0)
                if depth == 0:
                    break
            args.append(body[i + 1 : j])
            i = j + 1
        body = body[:k] + args[2] + body[i:]

    # TikZ pictures (timeline, framework): compile each on its own, then SVG
    keep = "\n".join(ln for ln in pre.splitlines() if re.match(r"\\(usepackage|usetikzlibrary|definecolor|setmainfont|XeTeX|newcommand)", ln)
                     and not re.search(r"geometry|caption|hyperref|natbib|algorithm|microtype|enumitem|float\}|titlesec|tcolorbox|ptitle|psubtitle|pbyline|finding|partheading", ln))  # fmt: skip
    tikz_names = []
    for k, tikz in enumerate(
        re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", body, re.S)
    ):
        name = f"tikz{k}"
        (tmp / f"{name}.tex").write_text(
            f"\\documentclass[border=4pt]{{standalone}}\n{keep}\n\\begin{{document}}\n{tikz}\n\\end{{document}}\n"
        )
        run(["xelatex" if zh else "pdflatex", "-interaction=nonstopmode", f"{name}.tex"], tmp)
        body = body.replace(tikz, f"\\includegraphics[width=1.0\\linewidth]{{{name}}}", 1)
        tikz_names.append(name)

    # figure widths as written in the source (pandoc drops them for embedded images)
    widths = ""
    for blk in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", body, re.S):
        lab = re.search(r"\\label\{(fig:[^}]+)\}", blk).group(1)
        w = re.search(r"width=([0-9.]*)\\linewidth", blk)
        widths += f'figure[id="{lab}"] img {{ width: {100 * float(w.group(1) or 1) if w else 100:.0f}%; }}\n'

    # figures: PDF -> SVG next to the temporary source
    for name in set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)):
        pdf = tmp / f"{name}.pdf" if name in tikz_names else here / figdir / f"{name}.pdf"
        run(["pdftocairo", "-svg", str(pdf), str(tmp / f"{name}.svg")], tmp)
    body = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}", r"\1{\2.svg}", body)

    # equation numbers (pandoc does not number displays) and references to them
    labels: dict[str, int] = {}

    def number(m: re.Match) -> str:
        n = len(labels) + 1
        lab = re.search(r"\\label\{(eq:[^}]+)\}", m.group(1))
        labels[lab.group(1) if lab else f"_{n}"] = n
        return "\\[" + re.sub(r"\\label\{eq:[^}]+\}", "", m.group(1)) + f"\\]EQNUMBER{n}Q"

    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", number, body, flags=re.S)
    body = re.sub(r"\\eqref\{(eq:[^}]+)\}", lambda m: f"({labels[m.group(1)]})", body)

    # algorithms -> nested lists in a box; references to them -> numbers
    algs: dict[str, int] = {}

    def alg(m: re.Match) -> str:
        algs[re.search(r"\\label\{(alg:[^}]+)\}", m.group(0)).group(1)] = len(algs) + 1
        return algorithm_to_list(m.group(0), len(algs), "算法" if zh else "Algorithm")

    body = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", alg, body, flags=re.S)
    body = re.sub(r"~?\\ref\{(alg:[^}]+)\}", lambda m: f" {algs[m.group(1)]}", body)

    # a line that ends in a CJK character followed by % continues without a space (pandoc would keep one)
    body = re.sub(r"([\u2e80-\u9fff\uff00-\uffef\u3000-\u303f“”‘’—…])%\n[ \t]*", r"\1", body)
    word = "摘要" if zh else "Abstract"
    body = re.sub(
        r"\\begin\{abstract\}\s*\\noindent(.*?)\\end\{abstract\}",
        lambda m: f"\\begin{{abstractbox}}\\textbf{{{word}}}\n\n{m.group(1)}\\end{{abstractbox}}",
        body,
        flags=re.S,
    )
    body = macro_arg(
        body,
        "finding",
        lambda a: f"\\begin{{finding}}{a}\\end{{finding}}",
    )
    body = re.sub(
        r"\\partheading\{(.*?)\}\{(.*?)\}",
        lambda m: f"\\section*{{{m.group(1)}{'：' if zh else '. '}{m.group(2)}}}",
        body,
    )
    body = plain_table(body)
    body = (
        body.replace("\\maketitle", "")
        .replace("\\vspace{-4mm}", "")
        .replace("\\bp{}", "~bp")
        .replace("\\bp", "~bp")
    )
    body = re.sub(
        r"\\appendix\s*\\section\{(.*?)\}",
        lambda m: f"\\section*{{{'附录 A　' if zh else 'Appendix A. '}{m.group(1)}}}",
        body,
    )
    body = re.sub(
        r"\\bibliographystyle\{.*?\}\s*\\bibliography\{.*?\}",
        f"\\\\section*{{{'参考文献' if zh else 'References'}}}",
        body,
    )
    for f in sorted((here / ("tables_zh" if zh else "tables")).glob("*.tex")):
        (tmp / ("tables_zh" if zh else "tables")).mkdir(exist_ok=True)
        (tmp / ("tables_zh" if zh else "tables") / f.name).write_text(plain_table(f.read_text()))
    macros = "\n".join(
        ln
        for ln in pre.splitlines()
        if ln.startswith("\\newcommand")
        and not re.search(r"finding|partheading|\\bp|\\hd|\\ptitle|\\psubtitle|\\pbyline", ln)
    )
    (tmp / "body.tex").write_text(
        f"\\documentclass{{article}}\n{macros}\n\\begin{{document}}{body}"
    )
    serif = (
        '"Songti SC", "Noto Serif CJK SC", "Source Han Serif SC", "PingFang SC", "Noto Sans CJK SC", serif'
        if zh
        else 'Charter, "Bitstream Charter", "Iowan Old Style", "Source Serif 4", Georgia, "Times New Roman", serif'
    )
    (tmp / "style.html").write_text(f"<style>{CSS.replace('SERIF', serif)}{widths}</style>")
    out = here / f"{src.stem}.html"
    run(["pandoc", "body.tex", "-f", "latex", "-t", "html5", "--standalone", "--mathml", "--wrap=none", "--number-sections", "--toc", "--toc-depth=2",
         "--citeproc", f"--bibliography={here / 'references.bib'}", "--embed-resources", "--include-in-header=style.html",
         "--include-before-body=before.html", "-M", f"pagetitle={title}", "-M", f"lang={'zh-CN' if zh else 'en'}",
         "-M", f"abstract-title={'摘要' if zh else 'Abstract'}", "-M", f"toc-title={'目录' if zh else 'Contents'}", "-M", "link-citations=true",
         "-M", "document-css=false", "-o", str(out)], tmp)  # fmt: skip

    html = out.read_text()
    html = re.sub(
        r'(<math display="block"(?:(?!</math>).)*</math>)\s*EQNUMBER(\d+)Q',
        r'<span class="eq">\1<span class="eqno">(\2)</span></span>',
        html,
        flags=re.S,
    )
    # captions get their numbers (pandoc numbers the references but not the captions)
    for tag, word in (
        ("figcaption", "图" if zh else "Figure"),
        ("caption", "表" if zh else "Table"),
    ):
        k = iter(range(1, 999))
        html = re.sub(
            rf"<{tag}>",
            lambda m, tag=tag, word=word, k=k: (
                f"<{tag}><strong>{word} {next(k)}{'　' if zh else '.'}</strong> "
            ),
            html,
        )
    # order: title, abstract, contents, text
    toc = re.search(r'<nav id="TOC".*?</nav>', html, re.S).group(0)
    html = html.replace(toc, "", 1)
    html = re.sub(
        r'(<div class="abstractbox">.*?</div>)',
        lambda m: m.group(1) + "\n" + toc,
        html,
        count=1,
        flags=re.S,
    )
    html = html.replace("<body>", "<body>\n<main>", 1).replace("</body>", "</main>\n</body>", 1)
    html = re.sub(r"(<table.*?</table>)", r'<div class="tablewrap">\1</div>', html, flags=re.S)
    assert "EQNUMBER" not in html and "[eq:" not in html and "[alg:" not in html, (
        "unresolved equation or algorithm reference"
    )
    out.write_text(html)
    print(f"{out} ({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

# builds the anonymous tacl draft from main.tex, so the numbers only live in one place
import re
from pathlib import Path

H = Path(__file__).resolve().parent
t = (H / "main.tex").read_text(encoding="utf-8").replace("\r\n", "\n")


def sub(a, b, n=1):
    global t
    assert t.count(a) == n, (a, t.count(a))
    t = t.replace(a, b)


sub("\\documentclass[11pt]{article}", "\\documentclass[11pt,a4paper]{article}")
sub("\\usepackage[preprint]{acl}", "\\usepackage[review]{acl}")
t, n = re.subn(r"\\author\{.*?\}\}\n", "\\\\author{Anonymous TACL submission}\n", t, flags=re.S)
assert n == 1
sub("\\url{https://github.com/RanaZaid26194/urdu-script-reliability}", "an anonymised repository (link withheld for review)")
sub("the first author, a native Urdu speaker,", "a native Urdu speaker")
sub("While typing, the first author flagged", "While typing, the annotator flagged")
sub("one native speaker (the first author)", "one native speaker")
sub("\\end{abstract}", "\\end{abstract}\n\\noindent\\textcolor{red}{\\textbf{Draft. Math, chain of thought and Roman Urdu numbers are waiting on a rerun.}}")

sub("\\paragraph{Datasets and romanization.}", """\\paragraph{Script robustness.} Comparing scripts on the same items is an active topic. \\citet{khullar2025scriptgap} report lower triage performance on romanized than native-script health queries in Indian languages and Nepali. \\citet{singh2026pumvr} measure per-item consistency across three Punjabi scripts for vision-language models, with McNemar tests. \\citet{karaisitt2026unseen} report label changes between Urdu text and its English translation in hate speech detection. \\citet{polas2026bengali} compares how often answers survive tool-made and native-speaker Bengali romanization. Paired per-item analysis across scripts is therefore not new in itself. Our focus is Urdu-script against Roman Urdu on the same labelled reasoning items, with a hand-written check.

\\paragraph{Datasets and romanization.}""")

# move the side analyses to the appendix
moved = []


def cut(start, end):
    global t
    a, b = t.index(start), t.index(end)
    assert a < b, (start, end)
    moved.append(t[a:b])
    t = t[:a] + t[b:]


cut("\\subsection{Stability and validity checks}", "\\subsection{Hand-written Roman Urdu}")
cut("\\paragraph{Confidence.}", "\\paragraph{CoT and flips.}")
cut("\\paragraph{Hypotheses.}", "\\section{Discussion}")
sub("\\subsection{Hand-written Roman Urdu}", "Sampling noise, parse failures and other validity checks are in the appendix.\n\n\\subsection{Hand-written Roman Urdu}")
sub("\\bibliography{refs}", "\\label{endmain}\n\\bibliography{refs}")
t = t.replace("\\end{document}", "\\section{Further Checks and Analyses}\n" + "".join(moved) + "\\end{document}")
(H / "main_tacl.tex").write_text(t, encoding="utf-8")

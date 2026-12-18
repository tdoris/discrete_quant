"""Audit of the Lean proofs: which axioms each audited theorem rests on.

    python formal/audit.py                 build nothing; run the audit
    python formal/audit.py --from FILE     audit saved output of
                                           ``lake env lean Audit.lean``

Run it after ``lake build`` in ``formal/``. It fails (exit status 1) when

  * ``lake env lean Audit.lean`` does not succeed;
  * a theorem named in ``Audit.lean`` has no line in the output, so its
    proof was not checked;
  * a theorem depends on an axiom outside Lean's standard classical three
    (``propext``, ``Classical.choice``, ``Quot.sound``); ``sorryAx``, the
    mark of an unfinished proof, is one such;
  * a source file under ``DiscreteQuant/`` contains ``sorry``, ``admit``,
    ``native_decide``, or declares an ``axiom``.

The standard axioms a theorem does use are reported, separately from the
verdict, because they are expected: Mathlib's real numbers and finite sums
are classical.

What a pass means: the statements in ``formal/`` are proved, by Lean's
kernel, from those axioms. It says nothing about the Python code, which
is tested and not verified; ``formal/README.md`` maps each theorem to the
contract that relies on it.

Standard library only.
"""

import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STANDARD = ("propext", "Classical.choice", "Quot.sound")
NAMESPACE = "DiscreteQuant"
FORBIDDEN = {
    "sorry": re.compile(r"\bsorry\b"),
    "admit": re.compile(r"\badmit\b"),
    "native_decide": re.compile(r"\bnative_decide\b"),
    "axiom declaration": re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\b", re.M),
}
_DEPENDS = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
_NONE = re.compile(r"'([^']+)' does not depend on any axioms")
_REQUEST = re.compile(r"^#print axioms\s+(\S+)", re.M)
_BLOCK_COMMENT = re.compile(r"/-.*?-/", re.S)
_LINE_COMMENT = re.compile(r"--[^\n]*")


def strip_comments(source):
    """Lean source without block and line comments (block comments do not
    nest in these files)."""
    return _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", source))


def requested(audit_source):
    """The theorems ``Audit.lean`` asks about, in order."""
    return _REQUEST.findall(strip_comments(audit_source))


def parse(output):
    """{theorem: tuple of axioms} from the output of ``#print axioms``.
    Names are reported without the namespace prefix. A list of axioms may
    be wrapped over several lines."""
    found = {}
    for name, axioms in _DEPENDS.findall(output):
        found[_short(name)] = tuple(a.strip() for a in axioms.replace("\n", " ").split(",") if a.strip())
    for name in _NONE.findall(output):
        found[_short(name)] = ()
    return found


def _short(name):
    prefix = NAMESPACE + "."
    return name[len(prefix):] if name.startswith(prefix) else name


def scan_sources(sources):
    """Problems found in {path: text}: one sentence per forbidden construct."""
    problems = []
    for path, text in sorted(sources.items()):
        code = strip_comments(text)
        for what, pattern in FORBIDDEN.items():
            if pattern.search(code):
                problems.append(f"{path}: contains {what}")
    return problems


def audit(output, audit_source, sources):
    """(problems, table). ``problems`` is empty when the audit passes;
    ``table`` lists (theorem, axioms) for every theorem asked about."""
    found, problems, table = parse(output), [], []
    names = requested(audit_source)
    if not names:
        problems.append("Audit.lean asks about no theorem")
    for name in names:
        if name not in found:
            problems.append(f"{name}: no result, so the proof was not checked")
            continue
        axioms = found[name]
        table.append((name, axioms))
        extra = [a for a in axioms if a not in STANDARD]
        if "sorryAx" in extra:
            problems.append(f"{name}: depends on sorryAx, an unfinished proof")
        extra = [a for a in extra if a != "sorryAx"]
        if extra:
            problems.append(f"{name}: depends on axioms outside the standard three: {extra}")
    problems += scan_sources(sources)
    return problems, table


def report(problems, table):
    lines = [f"Lean proof audit: {len(table)} theorems", ""]
    used = sorted({a for _, axioms in table for a in axioms if a in STANDARD}, key=STANDARD.index)
    lines.append("Standard classical axioms in use (expected): " + (", ".join(used) or "none"))
    lines += ["", "| Theorem | Axioms |", "|---|---|"]
    lines += [f"| `{name}` | {', '.join(axioms) or 'none'} |" for name, axioms in table]
    lines.append("")
    if problems:
        lines += ["FAILED:"] + [f"- {p}" for p in problems]
    else:
        lines.append("PASSED: every theorem is proved from the standard axioms alone; no sorry, "
                     "admit, native_decide or declared axiom in the sources.")
    lines += ["", "This checks the mathematics in formal/. The Python implementation is tested, "
                  "not verified."]
    return "\n".join(lines)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def lean_sources():
    out = {}
    for folder, _, files in os.walk(os.path.join(HERE, NAMESPACE)):
        for name in files:
            if name.endswith(".lean"):
                path = os.path.join(folder, name)
                out[os.path.relpath(path, HERE).replace(os.sep, "/")] = read(path)
    root = os.path.join(HERE, NAMESPACE + ".lean")
    if os.path.exists(root):
        out[NAMESPACE + ".lean"] = read(root)
    return out


def run_lean():
    """(ok, output) of ``lake env lean Audit.lean`` in ``formal/``."""
    try:
        done = subprocess.run(["lake", "env", "lean", "Audit.lean"], cwd=HERE, capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return False, "lake was not found: install elan (https://lean-lang.org) and run lake build"
    return done.returncode == 0, done.stdout + done.stderr


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--from", dest="saved", metavar="FILE",
                        help="audit saved output instead of running Lean")
    args = parser.parse_args(argv)
    if args.saved:
        ok, output = True, read(args.saved)
    else:
        ok, output = run_lean()
    problems, table = audit(output, read(os.path.join(HERE, "Audit.lean")), lean_sources())
    if not ok:
        problems.insert(0, "lake env lean Audit.lean failed:\n" + output.strip())
    text = report(problems, table)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

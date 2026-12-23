#!/usr/bin/env python3
"""Check relative markdown links in the active docs (and optionally archive).

Usage: python tools/ref/check_links.py [--all]
Links inside fenced code blocks are ignored. External URLs and pure anchors
are skipped. Missing files are reported with source line; anchors are only
checked to exist in the target if a simple heading/title match can be made
(optional, currently only reported for same-file anchors).
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LINK = re.compile(r'\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')

ACTIVE = [
    'README.md', 'docs/INDEX.md', 'docs/STATUS.md', 'docs/OPERATIONS.md',
    'docs/ARCHITECTURE.md', 'docs/DECISIONS.md', 'docs/ENGINE_FLOW.md',
    'docs/REQUIREMENTS.md', 'docs/IMPLEMENTATION_PLAN.md', 'docs/PRIOR_ART.md',
    'docs/MODELS/qwen3.md', 'docs/MODELS/qwen35.md', 'docs/MODELS/qwen4.md',
    'docs/MODELS/muse.md', 'docs/MODELS/femto.md',
    'docs/HISTORY/README.md', 'docs/HISTORY/ROUNDS.md', 'tools/ref/README.md',
]


def strip_code(text):
    out = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith('```'):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return '\n'.join(out)


def slug(s):
    s = s.strip().lower()
    s = re.sub(r'[^\w\- ]', '', s)
    return s.replace(' ', '-')


def headings(path):
    hs = set()
    try:
        for line in open(path, encoding='utf-8'):
            m = re.match(r'^#{1,6}\s+(.*)$', line)
            if m:
                hs.add(slug(m.group(1)))
    except OSError:
        pass
    return hs


def check(path):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return [(path, 0, path, 'FILE MISSING')]
    text = strip_code(open(full, encoding='utf-8').read())
    problems = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in LINK.finditer(line):
            target = m.group(1)
            if target.startswith(('http://', 'https://', 'mailto:', '#')):
                continue
            target = target.split('#', 1)[0]
            if not target:
                continue
            target = target.strip('<>')
            if target.startswith('file:'):
                continue
            dst = os.path.normpath(os.path.join(os.path.dirname(full), target))
            if not os.path.exists(dst):
                problems.append((path, lineno, target, 'missing target'))
                continue
            frag = m.group(1).split('#', 1)[1] if '#' in m.group(1) else None
            if frag and dst.endswith('.md') and os.path.isfile(dst):
                if slug(frag) not in headings(dst):
                    problems.append((path, lineno, target + '#' + frag, 'missing anchor'))
    return problems


def main():
    all_docs = '--all' in sys.argv
    files = list(ACTIVE)
    if all_docs:
        for base, _dirs, names in os.walk(os.path.join(ROOT, 'docs')):
            for n in sorted(names):
                if n.endswith('.md'):
                    rel = os.path.relpath(os.path.join(base, n), ROOT).replace('\\', '/')
                    if rel not in files:
                        files.append(rel)
    bad = 0
    for f in files:
        problems = check(f)
        for p in problems:
            bad += 1
            print(f'{p[0]}:{p[1]}: {p[3]}: {p[2]}')
    print(f'checked {len(files)} files; {bad} problem(s)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())

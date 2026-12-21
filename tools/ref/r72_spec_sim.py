# Round 72 spec probe: simulate Session's prompt-lookup loop (session.rs:1001-1301)
# on the p2 prompt using the greedy baseline ids observed in the r75 window.
# Read-only; writes tools/ref/r72_spec_sim.txt.
PROMPT = [200000, 954, 7202, 27756, 92637, 67072, 1278, 290, 37463, 10877, 2467, 290,
          9943, 9240, 29756, 11324, 290, 56037, 51407, 341, 290, 24681, 52211, 93111,
          2185, 290, 65741, 26, 589, 7202, 27756, 92637, 67072, 1278, 290, 37463, 10877,
          2467, 290, 9943, 9240, 29756, 11324, 290, 56037, 51407, 341, 290, 24681, 52211,
          93111, 2185, 290, 65741, 26]
# Greedy target continuation observed in r75_final_p2.txt / r75_ab_many_0.txt (16 tokens).
BASE = [589, 7202, 27756, 92637, 67072, 1278, 290, 37463, 10877, 2467, 290, 9943, 9240,
        29756, 11324, 290]
MAX_NEW = 16


def lookup(history, ngram, k):
    """session.rs prompt_lookup_draft (lines 352-381)."""
    n = len(history)
    if k == 0 or ngram == 0 or n <= ngram:
        return []
    needle = history[n - ngram:]
    found = None
    for pos in range(n - ngram - 1, -1, -1):
        if history[pos:pos + ngram] == needle and pos + ngram < n:
            found = pos
            break
    if found is None:
        return []
    src = found + ngram
    return history[src:src + k]


def run(ngram=3, k0=4, label=""):
    history = list(PROMPT)
    gen = []
    k_cur = k0
    drafted = accepted = 0
    steps = []
    while len(gen) < MAX_NEW:
        remaining = MAX_NEW - len(gen)
        k_eff = min(k_cur, remaining)
        drafts = lookup(history, ngram, k_eff) if remaining > 1 and k_eff > 0 else []
        if not drafts:
            tok = BASE[len(history) - len(PROMPT)] if len(history) - len(PROMPT) < len(BASE) else None
            if tok is None:
                break
            gen.append(tok); history.append(tok)
            steps.append("single tok=%d" % tok)
            continue
        k = len(drafts)
        # Target prediction before draft i is BASE[len(history)-len(PROMPT)+i] while
        # the accepted prefix matches the baseline; r = accepted count.
        r = k
        next_tok = None
        for i in range(k):
            idx = len(history) - len(PROMPT) + i
            pred = BASE[idx] if idx < len(BASE) else None
            if pred != drafts[i]:
                r = i
                next_tok = pred
                break
        if r == k:
            idx = len(history) - len(PROMPT) + k
            next_tok = BASE[idx] if idx < len(BASE) else None  # bonus (unemitted here)
        # adaptive k: grow on full accept, shrink to accepted on rejection
        if r == k:
            k_cur = min(k_cur + 1, 8)
        else:
            k_cur = max(1, r)
        drafted += k
        accepted += r
        max_emit = MAX_NEW - len(gen)
        emitted = 0
        stopped = False
        for t in drafts[:r]:
            if emitted >= max_emit:
                break
            gen.append(t); history.append(t); emitted += 1
        if emitted < max_emit and next_tok is not None:
            gen.append(next_tok); history.append(next_tok); emitted += 1
        keep = min(emitted, r)
        steps.append("verify k=%d drafts=%s r=%d next=%s emitted=%d genlen=%d k_next=%d"
                     % (k, drafts, r, next_tok, emitted, len(gen), k_cur))
        if emitted <= r:
            break
        if len(gen) >= MAX_NEW:
            break
        # continuing path: next was emitted and is fed; history already has it
    return gen, drafted, accepted, steps


out = []
for ngram, k0 in ((3, 4), (4, 4), (5, 4), (3, 8)):
    gen, d, a, steps = run(ngram=ngram, k0=k0)
    out.append("=== p2, --spec prompt --spec-ngram %d --spec-k %d, max_new %d ===" % (ngram, k0, MAX_NEW))
    out.extend("  " + s for s in steps)
    out.append("  generated=%s" % gen)
    out.append("  matches baseline 16 ids: %s" % (gen[:len(BASE)] == BASE))
    out.append("  spec_drafted=%d spec_accepted=%d (%.1f%%)" % (d, a, 100.0 * a / d))
    out.append("")

# No-repeat control: 6-token prompt ("The capital of France is", ids not needed for
# the lookup: a 6-token history has no repeated 3-gram, so drafts == []).
ctrl = [200000, 954, 791, 3863, 374, 1051]
out.append("=== control: 6-token no-repeat history -> lookup(ngram=3, k=4) ===")
out.append("  drafts=%s" % lookup(ctrl, 3, 4))
out.append("  drafts(ngram=2,k=4)=%s" % lookup(ctrl, 2, 4))

open(r"S:\work\inf\tools\ref\r72_spec_sim.txt", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))

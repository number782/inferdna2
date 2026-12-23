#!/usr/bin/env python3
"""Cross-model smoke test for shared tokenizer / flow / session changes.

Runs cheap, deterministic checks on the dev box's local models (missing files
are SKIPped, not failed):

    python tools/ref/smoke_models.py            # tokenizer/chat-template/flow only
    python tools/ref/smoke_models.py --gen      # + short raw generation (qwen3, qwen35, qwen4)
    python tools/ref/smoke_models.py --heavy    # + qwen3-30b, muse, femto generation
    python tools/ref/smoke_models.py --all      # --gen + --heavy

Checks (round 114/115 baseline):
- tok ids for "The capital of France is" (qwen4, femto);
- tok --chat token counts (qwen3 17, qwen35 17, muse 157, qwen4 28, femto 20);
- flow: qwen4 gaps {moe.grouped, schedule.read, schedule.spec}; qwen35 dense
  gaps {schedule.spec}; qwen35moe no partial/missing; femto loop/prism +
  engine.gpu gap; qwen3/muse "gaps: none".
- "--gen": raw 8-token greedy ids for "The capital of France is".
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, 'target', 'release', 'inferdna2.exe')
PROMPT = 'The capital of France is'

MODELS = {
    'qwen3': r'models\Qwen3-0.6B-Q4_K_M.gguf',
    'qwen35': r'S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf',
    'qwen4': r'S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
    'muse': r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf',
    'qwen35moe': r'S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf',
    'qwen30b': r'models\Qwen3-30B-A3B-IQ3_XXS.gguf',
    'femto': r'S:\qwen4\femto-mini-1.0_26B.gguf',
}

# Expected greedy ids for raw "The capital of France is", max-new 8, temp 0.
RAW8 = {
    'qwen3': [12095, 13, 576, 6722, 315, 9625, 374, 1083],
    'qwen35': [11751, 13, 198, 32, 13, 2912, 198, 33],
    'qwen4': [11751, 13, 561, 6511, 314, 9338, 369, 11751],
    'qwen30b': [12095, 13, 15920, 315, 279, 2701, 374, 279],
    'muse': [13796, 26, 589, 7963, 323, 26049, 373, 30827],
    'femto': [152717, 13, 68014, 371, 151451, 149879, 151194, 149884],
}

failures = []
skipped = []


def run(args, timeout=240):
    try:
        p = subprocess.run([EXE] + args, cwd=ROOT, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return '', 'TIMEOUT'
    return p.stdout.decode('utf-8', 'replace'), p.stderr.decode('utf-8', 'replace')


def check(name, cond, detail=''):
    if cond:
        print(f'PASS  {name}')
    else:
        print(f'FAIL  {name}  {detail}')
        failures.append(name)


def ids_in(text):
    m = re.search(r'generated ids: \[([0-9, ]+)\]', text)
    return [int(x) for x in m.group(1).split(',')] if m else None


def tok_chat_count(model, out):
    m = re.search(r'tokens \((\d+)\):', out)
    return int(m.group(1)) if m else None


def has_model(key):
    return os.path.exists(MODELS[key])


def fast_checks():
    # ---- tokenizer text ids (known) ----
    for key, want in [('qwen4', [760, 6511, 314, 9338, 369]),
                      ('femto', [371, 151451, 149879, 151194, 149884])]:
        if not has_model(key):
            skipped.append(f'{key}:missing')
            continue
        out, err = run(['tok', MODELS[key], PROMPT])
        m = re.search(r'tokens \(\d+\): \[([0-9, ]+)\]', out)
        got = [int(x) for x in m.group(1).split(',')] if m else None
        check(f'tok ids {key}', got == want, f'got {got} want {want}')

    # ---- chat template render (token count) ----
    for key, want in [('qwen3', 17), ('qwen35', 17), ('muse', 157),
                      ('qwen4', 28), ('femto', 20)]:
        if not has_model(key):
            skipped.append(f'{key}:missing')
            continue
        out, err = run(['tok', MODELS[key], PROMPT, '--chat'])
        got = tok_chat_count(key, out)
        check(f'tok --chat {key}', got == want, f'got {got} want {want}')
        if key == 'qwen4':
            check('qwen4 real template (no fallback)',
                  'using built-in ChatML fallback' not in err and 'reasoning effort is set to off' in out.lower(),
                  'template fallback or missing effort line')
        if key == 'femto':
            check('femto inkling effort 0.9', 'effort level' in out.lower() and '0.9' in out, out[:120])

    # ---- flow wiring ----
    if has_model('qwen4'):
        out, _ = run(['flow', MODELS['qwen4']])
        gaps = out.split('gaps:', 1)[1].split('next / reuse plan:', 1)[0] if 'gaps:' in out else ''
        for cap in ['moe.grouped', 'schedule.read', 'schedule.spec']:
            check(f'qwen4 flow gap {cap}', cap in gaps, gaps[:200])
        for stage in ['engine.wiring', 'mixer.full', 'indexer.select', 'state.snapshot', 'moe.cache']:
            check(f'qwen4 flow fast {stage}', re.search(rf'{re.escape(stage)}\s+fast\b', out) is not None, '')
        check('qwen4 flow engine fast', re.search(r'engine\.wiring\s+fast', out) is not None, 'engine not fast')
    if has_model('femto'):
        out, _ = run(['flow', MODELS['femto']])
        check('femto flow loop line', 'loop: 12 core layers x3 passes = 48 slots' in out)
        check('femto flow prism/shortconv/rel', all(x in out for x in ['Hadamard-folded weights', 'mixer.shortconv', 'mixer.loop', 'rel_bias=true', 'prism=true']))
        gaps = out.split('gaps:', 1)[1].split('next / reuse plan:', 1)[0] if 'gaps:' in out else ''
        for cap in ['moe.grouped', 'moe.cache', 'gpu.kernels', 'state.snapshot']:
            check(f'femto flow gap {cap}', cap in gaps, gaps[:200])
        check('femto flow no unresolved module', 'no registered module' not in out, 'unresolved module')
    if has_model('qwen35moe'):
        out, _ = run(['flow', MODELS['qwen35moe']])
        gaps = out.split('gaps:', 1)[1].split('next / reuse plan:', 1)[0] if 'gaps:' in out else ''
        check('qwen35moe grouped fast', re.search(r'moe\.grouped\s+fast', out) is not None)
        check('qwen35moe no partial/missing gaps', 'partial' not in gaps and 'missing' not in gaps, gaps[:200])
    if has_model('qwen3'):
        out, _ = run(['flow', MODELS['qwen3']])
        check('qwen3 flow gaps none', 'gaps: none' in out)
    if has_model('muse'):
        out, _ = run(['flow', MODELS['muse']])
        check('muse flow gaps none', 'gaps: none' in out)


def gen_checks(keys):
    for key in keys:
        if not has_model(key):
            skipped.append(f'{key}:missing')
            continue
        if key not in RAW8:
            continue
        out, err = run(['run', MODELS[key], '--prompt', PROMPT, '--raw', '--max-new', '8',
                        '--temp', '0', '--token-ids'], timeout=420)
        got = ids_in(out)
        check(f'raw8 {key}', got == RAW8[key], f'got {got} want {RAW8[key]}')


def main():
    args = sys.argv[1:]
    if not os.path.exists(EXE):
        print(f'missing {EXE}; run cargo build --release first')
        return 2
    print(f'smoke_models: {EXE}')
    fast_checks()
    if '--gen' in args or '--all' in args:
        gen_checks(['qwen3', 'qwen35', 'qwen4'])
    if '--heavy' in args or '--all' in args:
        gen_checks(['qwen30b', 'muse', 'femto'])
    if skipped:
        print(f'skipped: {", ".join(sorted(set(skipped)))}')
    print(f'result: {len(failures)} failure(s)')
    for f in failures:
        print(f'  - {f}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())

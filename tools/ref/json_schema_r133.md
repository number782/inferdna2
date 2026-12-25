# Round 133 — JSON Schema remaining items (schema2, task-30)

Single production file changed: `crates/inferdna2-serve/src/json_grammar.rs` (+ tests there).
No `server.rs` / `session.rs` change was needed: schema validation lives in
`parse_json_schema_format` (`json_grammar.rs`), which `server.rs:698` calls for
`response_format.type == "json_schema"`; the token mask is the existing
`SchemaConstraint` / `schema_allowed_tokens` path. No docs/commit.

> Diff note: `git diff --stat` with the default Myers algorithm reports a noisy
> alignment (~8.6k/5.5k) because the new regex engine and test block are large
> and share many short lines; `git diff --histogram --stat` gives the real
> change: **+3537 / −372** lines (file 7766 → 10931 lines).

## Test summary

| Command | Result |
|---|---|
| `cargo test --release -p inferdna2-serve json_grammar` | **46 passed; 0 failed** (32 existing + 14 new) |
| `cargo test --release -p inferdna2-serve` | **98 passed; 0 failed; 0 ignored** (+1 ignored doctest) |
| `cargo build --release -p inferdna2-cli --bin inferdna2` | exit 0 |
| `cargo check --release -p inferdna2-serve` | exit 0 |

New tests (all in `json_grammar::tests`):

* `schema_pattern_regex_subset`
* `schema_pattern_prefix_pruning_and_unicode`
* `schema_pattern_unsupported_constructs`
* `schema_format_valid_and_invalid`
* `schema_format_errors_and_prefix_pruning`
* `schema_multiple_of_exact`
* `schema_multiple_of_prefix_pruning`
* `schema_multiple_of_errors`
* `schema_unique_items_scalars`
* `schema_unique_items_errors_and_mask`
* `schema_combinators_anyof_oneof`
* `schema_combinators_allof_not`
* `schema_leading_whitespace_guard`
* `schema_leading_whitespace_token_mask`

Existing tests were kept green; the only edits to existing tests were:
`oneOf`/`anyOf`/`allOf`/`not`/`pattern`/`format`/`multipleOf`/`uniqueItems` moved
out of the "unknown keyword" list (they are now recognized; unsupported *forms*
are covered by the new tests), and one wrapper-validation expectation changed
from `unsupported schema keyword 'format'` to `schema keyword 'format' is not
valid with type 'boolean'` (format is now recognized but only valid on strings).

## Per-item status

| # | Item | Status | Notes |
|---|---|---|---|
| 1 | `pattern` | **DONE** | Code-point NFA over decoded string content; unanchored search; `^`/`$`; prefix pruning incl. pending UTF-8; unsupported constructs 400. |
| 2 | `format` | **DONE** | `date-time`, `date`, `time`, `email`, `uuid`, `ipv4`, `ipv6`, `hostname` compiled to exact regex automata; unknown format 400; format length ranges intersect `minLength`/`maxLength`. |
| 3 | `multipleOf` | **DONE** | Exact decimal division (no f64); 0/negative 400; bounds+multipleOf prefix pruning; exact end-of-value check; documented 12-digit / exp ±12 range. |
| 4 | `uniqueItems` | **DONE (scalar arrays)** | Canonical value tracking (decoded strings, exact numbers, bool/null, enum/const); duplicate rejected at element end; arrays of objects/arrays 400. |
| 5 | `oneOf`/`anyOf`/`allOf`/`not` | **DONE (tractable subset)** | `anyOf`/`oneOf` over scalar literal branches (union; `oneOf` requires disjoint branches); `allOf` merges scalar constraints (string lengths/pattern/format, numeric bounds, `multipleOf` LCM, literal intersection); `not` filters scalar literals from enum/const/boolean/null/anyOf/oneOf. Unsupported forms 400 with clear reasons. |
| 6 | Leading-whitespace budget guard | **DONE** | 32-byte cap before the root in both `json_object` and `json_schema`; after the cap only tokens starting the root value are allowed; whitespace between structural tokens uncapped; normal leading whitespace unchanged. |

## Supported / rejected matrix

### `pattern` (type `string` only)

| Construct | Supported | Notes |
|---|---|---|
| literals incl. non-ASCII (`é`, `😀`) | yes | matched against decoded content; `\u00e9` and `é` are the same character |
| `.` | yes | any code point except `\n`, `\r`, U+2028, U+2029 |
| `*` `+` `?` `{m}` `{m,}` `{m,n}` | yes | counts ≤ 64; lazy/stacked quantifiers rejected |
| `[a-z0-9_]`, `[^...]` | yes | ranges, escapes inside classes; `-` literal at start/end |
| `|`, `(...)`, `(?:...)` | yes | |
| `^`, `$` | yes | start/end of the whole string (no multiline) |
| `\d \w \s \D \W \S` | yes | ASCII definitions (`\w` = `[A-Za-z0-9_]`, `\s` = `[\t\n\v\f\r ]`) |
| `\n \r \t \f \v \0`, `\xHH`, `\uHHHH`, escaped metacharacters | yes | |
| unanchored search | yes | JSON Schema semantics; use `^...$` to anchor |
| lookaround `(?=`, `(?!`, `(?<=`, `(?<!` | **400** | `unsupported group construct` |
| flags `(?i)`, named groups `(?P<...>)` | **400** | `unsupported group construct` |
| backreferences `\1`, `\b`/`\B`, `\p{...}` | **400** | `unsupported escape` |
| lazy `a*?`, stacked `a**` | **400** | `lazy/stacked quantifiers are not supported` |
| empty classes `[]`, `[^]` | **400** | `unclosed '['` |
| pattern > 1024 chars / automaton > 4096 states | **400** | `too long` / `exceeds ... states` |
| `pattern` on non-string type | **400** | `not valid with type '...'` |
| `pattern` + `enum`/`const` | **400** | `cannot be combined with 'enum'/'const'` |
| `pattern` + `minLength`/`maxLength`/`format` | yes | all intersected |

### `format` (type `string` only)

| Format | Accepted | Rejected / limits |
|---|---|---|
| `date` | `YYYY-MM-DD`, exact calendar incl. leap years (`2024-02-29`, `2000-02-29`) | `2023-02-29`, `1900-02-29`, `2100-02-29`, `2023-04-31`, `2023-13-01`, `2023-1-1` |
| `time` | `HH:MM:SS[.frac](Z|±HH:MM)`, `T`/`Z` case-insensitive (`12:34:56z`) | `24:00:00Z`, `12:60:00Z`, `12:34:60Z` (leap second `:60` rejected), missing offset, `+24:00`, `+05:60` |
| `date-time` | `date` + `[Tt]` + `time` | bad calendar date, space separator, missing offset, `24:00:00Z` |
| `email` | practical dot-atom local part + hostname domain with ≥1 dot; total ≤ 254 | empty local/domain, leading/trailing/double dots, bad domain labels, spaces, trailing dot |
| `uuid` | 8-4-4-4-12 hex, case-insensitive | wrong length/grouping, non-hex |
| `ipv4` | 4 decimal octets 0–255, no leading zeros | `256.*`, `01.*`, wrong octet count, CIDR suffix |
| `ipv6` | 8-group and `::`-compressed forms, hex 1–4 digits/group | IPv4-mapped suffix (`::ffff:192.0.2.1`), zone id (`%eth0`), `:::`, `1::2::3`, 5-digit group |
| `hostname` | RFC 1123 labels 1–63 chars, alnum + internal hyphen, total ≤ 253, no trailing dot | leading/trailing hyphen, empty label, `_`, 64-char label, trailing dot, `:port`, non-ASCII |
| unknown format | — | **400** `unsupported schema.format '...'` |
| non-string format / non-string type | — | **400** |
| format + `minLength`/`maxLength` | intersected; unsatisfiable → **400** `exceeds` | e.g. `uuid` + `minLength: 37` rejected |

### `multipleOf` (type `number` / `integer`)

| Case | Behaviour |
|---|---|
| positive decimal (`0.01`, `0.1`, `3`, `2.5`, `0.0001`, `1e-4`, `1e2`) | exact: `v / m` integrality via decimal digit arithmetic; `1.23` is a multiple of `0.01`; `0.1` is a multiple of `0.01`; `1.5` is **not** a multiple of `1` |
| integer type | integer values that are multiples of `m`; `multipleOf: 0.5` accepts every integer; `multipleOf: 1.5` accepts `0, ±3, ±6, ...` |
| `0`, negative, non-number | **400** (`greater than 0` / `must be a number`) |
| > 12 significant digits or exponent outside `[-12, 12]` | **400** |
| with numeric bounds | bounds must also be ≤ 12 significant digits and exponent in `[-12, 12]`; otherwise **400** |
| end of value | number may only end (delimiter/EOF) when the exact value is a multiple |
| prefix pruning with bounds | exact: `2` dead for `[10,20]` + `multipleOf: 7`; `1e` dead for `multipleOf: 3`; `-1` dead for `[0,10]` + `multipleOf: 5`; `3e1` dead for `[0,10]` + `multipleOf: 3` |
| without bounds | every prefix is extendable (append digits / exponent); only end check applies |
| on non-number type | **400** `not valid with type '...'` |

### `uniqueItems` (type `array`)

| Case | Behaviour |
|---|---|
| scalar items: string / number / integer / boolean / null / enum / const | supported; emitted values tracked by canonical value |
| string equality | decoded content: `"a"` and `"\u0061"` collide; `"é"` and `"\u00e9"` collide |
| number equality | exact mathematical value: `1`, `1.0`, `1e0` collide; `0` and `-0` collide; `1.5` and `15e-1` collide |
| duplicate | rejected when the element ends (delimiter/close); a token that is only a prefix of a longer number stays allowed |
| `uniqueItems: false` | no-op |
| items object / array | **400** `only supported for arrays of scalar items` |
| non-boolean `uniqueItems` | **400** |
| on non-array type | **400** |
| combined with `minItems`/`maxItems` | supported |

### `anyOf` / `oneOf` / `allOf` / `not`

| Form | Behaviour |
|---|---|
| `anyOf` over `enum`/`const`/`boolean`/`null` branches | union of literals |
| `oneOf` over disjoint literal branches | union of literals |
| `oneOf` with overlapping branches (incl. `1` vs `1.0`) | **400** `overlap` (exactly-one cannot be guaranteed by a positive grammar) |
| `anyOf`/`oneOf` with a non-literal branch (`type: string`, object, …) | **400** `only supported when every branch is a scalar ... literal schema` |
| `anyOf`/`oneOf` combined with other constraint keywords | **400** `cannot be combined` |
| `allOf` literal branches | intersection (numbers by value); optional plain `type` branch filters |
| `allOf` same-type string branches | `minLength` = max, `maxLength` = min, all `pattern`/`format` regexes intersected; unsatisfiable → **400** |
| `allOf` same-type number/integer branches | tightest bounds; `multipleOf` = exact rational LCM (`0.5`+`0.3` → `1.5`); unsatisfiable → **400** |
| `allOf` boolean/null branches | literal intersection |
| `allOf` object/array branches | **400** `object/array merging is not supported` |
| `allOf` mixed types | **400** `incompatible types` |
| `not` with `enum`/`const`/`boolean`/`null` (or `anyOf`/`oneOf` literal union) | excluded values removed; excluding everything → **400** `unsatisfiable` |
| `not` against unconstrained string/number/integer | **400** `only supported to exclude scalar literals ...` |
| `not` with a non-literal schema | **400** `only supported when its schema is a scalar ... literal schema` |

### Leading-whitespace budget guard

| Case | Behaviour |
|---|---|
| `json_object` | ≤ 32 leading whitespace bytes before `{`; 33rd whitespace byte rejected; normal leading spaces/newlines/tabs unchanged |
| `json_schema` | ≤ 32 leading whitespace bytes before the root value (object, array, string, number, …); 33rd rejected |
| after 32 bytes | token mask allows only tokens whose first byte starts the root value (e.g. `{`); whitespace-only tokens and whitespace-prefixed tokens that would exceed the cap are masked |
| between structural tokens | uncapped (e.g. `[1,` + 100 spaces + `2]` accepted) |
| trailing whitespace | unchanged: `json_schema` allows only EOS/EOT after the root; `json_object` allows trailing whitespace |

## Semantics / limits (documented in the module header)

* `pattern`/`format` run on **decoded** string content (JSON escapes decoded first),
  as a code-point NFA driven by the byte-level string machine; a string is accepted
  only when every attached regex accepts. Prefix pruning includes pending multi-byte
  UTF-8 sequences (a lead byte that cannot start any allowed code point is rejected
  immediately).
* `format` is compiled to exact regexes; no separate semantic pass is needed.
  `time`/`date-time` reject leap second `:60`; `ipv6` excludes IPv4-mapped suffixes
  and zone ids; `email` is practical (no quoted local parts, no IP-literal domains,
  no comments, no Unicode local parts; local-part ≤ 64 not enforced, total ≤ 254);
  `hostname` has no trailing dot.
* `multipleOf` is exact decimal (no `f64`). Range limits: `multipleOf` ≤ 12
  significant digits and exponent in `[-12, 12]`; when combined with numeric bounds,
  the bounds must also be ≤ 12 significant digits and exponent in `[-12, 12]`.
  Prefix pruning is exact when bounds are present; without bounds every prefix is
  extendable.
* `uniqueItems` is limited to scalar items; arrays of objects/arrays are rejected
  at compile time. Seen values live in the machine state, so the mask cache is keyed
  by the emitted value set (fine for bounded/short arrays; unbounded arrays grow the
  state with the number of distinct values).
* `oneOf`/`anyOf` are literal unions only; `allOf` is scalar-only; `not` only
  filters scalar literal sets. Everything else is a clear 400.
* Leading whitespace cap is 32 **bytes** (`MAX_LEADING_WS_BYTES`), applied in
  `JsonState::advance` (`json_object`) and `SMode::LeadWs` (`json_schema`).

## Live validation (Qwen3-0.6B-Q4_K_M)

Command: `python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r133_schema_live.py`
(own `inferdna2 serve` child on port 18133; only that child terminated).
Script: `tools/ref/scan_work/r133_schema_live.py`; log: `tools/ref/scan_work/r133_schema_live.log`.

**NOT RUN — HALT order.** The live run was queued behind the shared GPU lock
(`gpu.lock` held by another agent's Qwen4/Qwen35-MTP job) and had not acquired
the lock or started its server when the user's HALT order arrived; the job was
cancelled immediately and no lock/process of mine remained (my `gpu_lock.py`
waiter was killed; `gpu.lock` stayed with the other agent's PID 6508). The live
log `r133_schema_live.log` is empty (0 bytes), so **no live evidence was
collected in round 133**. The harness `r133_schema_live.py` is ready to run
unchanged when GPU work resumes:

```
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\r133_schema_live.py
```

It covers: `pattern` (`^[A-Z]{2}-[0-9]{3}$`, `^[a-z]+$`), `format` (date, uuid,
ipv4, email), `multipleOf` (integer 5 in [10,50], number 0.01 in [0,100]),
`uniqueItems` (2–4 distinct tags), `anyOf` (red/green/blue), `allOf`
(integer multiple of 5 in [0,100]), `not` (enum minus `pending`), the r132
leading-whitespace failing prompt/schema (expects JSON with ≤ 32 leading
whitespace bytes and `finish_reason: stop`), and 10 400-matrix cases.

What *was* verified without the GPU: all 46 `json_grammar` unit tests (including
the token-mask tests for `uniqueItems` and the leading-whitespace guard) and the
full `inferdna2-serve` suite (98 passed) on the final code; the CLI binary built
successfully (exit 0) with the new grammar. The first build attempt failed only
because another agent's running `inferdna2.exe` held the binary file
(`failed to remove ... Access is denied`); the retry succeeded.

## Files

* `crates/inferdna2-serve/src/json_grammar.rs` — only production file changed
  (regex engine, format automata, `multipleOf`, `uniqueItems`, combinators,
  leading-whitespace guard, docs, 14 new tests).
* `tools/ref/scan_work/r133_schema_live.py` — live test harness.
* `tools/ref/scan_work/r133_schema_live.log` — live run output.
* `tools/ref/scan_work/r133_schema_report.md` — this report.
* `tools/ref/scan_work/schema2_*.log` — build/test logs.

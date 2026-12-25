# Round 132 — `json_schema` subset extras (serve-schema, task-24)

**Status: DONE (unit tests green; live validation 77/79 checks, 2 from one prompt that hit `max_tokens`).**
Single production file changed: `crates/inferdna2-serve/src/json_grammar.rs` (+ tests there). No
`server.rs`/`session.rs` change was needed: schema validation lives in
`parse_json_schema_format` (`json_grammar.rs`), which `server.rs:698` calls for
`response_format.type == "json_schema"`; `session.rs` only carries the compiled `Arc<JsonSchema>`.
No docs/commit.

## Supported / rejected matrix

### Newly supported (round 132)

| Keyword | Applies to | Semantics | Conflict / error handling |
|---|---|---|---|
| `const` | scalar: string, number, integer, boolean, null | value must equal the const; emitted in **canonical JSON encoding** (`serde_json::to_string`), e.g. `10`, `2.5`, `true`, `null`, `"café"` (raw UTF-8, not `\u00e9`). Escape-equivalent spellings are rejected like `enum`. | `const` + `type`: type compatibility like `enum` (`integer` requires an integer literal; `number` accepts integer-valued literals). `const` + `enum`: intersection — at least one enum value must equal the const value (numbers by mathematical value, so `1 == 1.0`, `2 == 2.0`); emitted bytes are the const's canonical encoding. Object/array const values → 400. `const` + any object/array/length/numeric keyword → 400 (`cannot be combined with 'const'`). |
| `minLength`, `maxLength` | `string` | Length in **Unicode code points**, not bytes: raw UTF-8 sequence = 1 cp, simple escape (`\n`, `\"`, …) = 1 cp, `\uXXXX` = 1 cp, valid surrogate pair (`\uD83D\uDE00`) = **1** cp. `minLength` > `maxLength` → 400. | Only valid with `type: "string"`; on other types → 400. `maxLength: 0` allows only `""`. |
| `minimum`, `maximum` | `number`, `integer` | Inclusive bounds, compared **exactly** as decimal values (no `f64`): sign, significant digit string, decimal exponent. Big integers beyond 2^53 and long fractions are exact. | Non-number value (`true`, `"1"`, `null`) → 400. Unsatisfiable bounds (`minimum > maximum`, or equal bounds with an exclusive bound, or an empty integer range like `2.1..2.4`) → 400. |
| `exclusiveMinimum`, `exclusiveMaximum` | `number`, `integer` | Numeric draft-07 form: strict bound. **Draft-04 boolean form is also supported**: `"exclusiveMinimum": true` with `minimum` means `> minimum`; `false` is a no-op; `true` without `minimum` → 400 (same for maximum). When several bounds apply (`minimum` + numeric `exclusiveMinimum`, etc.) the **tightest** wins (higher lower bound / lower upper bound; on equality exclusive wins). | `"exclusiveMinimum": "5"` / `null` → 400. |
| `minProperties`, `maxProperties` | `object` | Count of **emitted** properties (skipped optional properties do not count). Combined with declaration-order emission and `required` (absent `required` ⇒ all declared properties required, as before). `maxProperties` also stops the comma path, so a 4th declared property cannot be emitted. | `minProperties` > number of declared properties → 400 (unsatisfiable); `maxProperties` < number of required properties → 400; `minProperties` > `maxProperties` → 400. Non-object types → 400. |

`integer` bounds are converted at compile time to **exact inclusive integer bounds**:
`minimum 1.5` → `>= 2`, `minimum 2.0` → `>= 2`; `exclusiveMinimum 2` → `>= 3`;
`exclusiveMinimum 2.5` → `>= 3`; `maximum 2.5` → `<= 2`; `exclusiveMaximum 2` → `<= 1`;
`exclusiveMaximum 2.5` → `<= 2`. This makes bounds apply to the mathematical integer value and
keeps prefix/pruning checks exact (an empty integer range is rejected at compile time).

### Still rejected with 400 (unchanged)

`oneOf`, `anyOf`, `allOf`, `not`, `$ref`, `$defs`, `definitions`, `pattern`, `format`,
`multipleOf`, `uniqueItems`, `nullable`, `default`, `examples`, `$schema`, `prefixItems`,
`contains`, `propertyNames`, `if`/`then`/`else`, `dependentRequired`, `Dependencies`, and any
other keyword not in the supported list. The error now lists the full supported keyword set.
`enum` cannot be combined with object/array/length/numeric keywords (400); `const` cannot be
combined with object/array/length/numeric keywords (400). Schema-valued `additionalProperties`,
tuple `items`, type arrays and `additionalProperties`-like object keywords remain unsupported.
The `response_format.json_schema` wrapper is unchanged (`name`/`schema`/`strict`/`description`).

### Interactions kept from round 129

Declaration-order emission; `required`; `additionalProperties` (boolean accepted, never emits
extra keys); `minItems`/`maxItems`; nested objects/arrays; scalar `enum`; `title`/`description`
ignored; leading whitespace before the root value and between structural tokens allowed;
no trailing whitespace/tokens after the root value (only EOS/EOT); EOS/EOT offered only when the
root value is complete.

## Semantics choices / implementation notes

* **Exact decimals (`Dec`)**: `sign * int(digits) * 10^exp`, normalized (no leading/trailing
  zeros). Comparison: sign → MSD position (`exp + len - 1`) → digit-by-digit with zero padding.
  No `f64` anywhere in bound evaluation. Bound values come from the schema's canonical
  `serde_json::Number` text; generated numbers are parsed exactly from their raw prefix text.
  Generated exponent digits saturate only far outside f64 range (1e15); schema bounds are limited
  by `serde_json` to f64 range, so comparisons remain exact.
* **Prefix reachability pruning (token mask)**: the number state carries the raw prefix text, and
  a prefix is kept only if some extension can still land inside the bounds. The reachable set is
  derived exactly per state:
  - after `-`: `(-inf, 0]`; after integer/fraction digits: `union_{k in Z} [a*10^k, b*10^k)`
    (`[P, P+1)` for an integer part `P`; `[P.F, P.F + 10^-len(F))` for a fraction);
  - `0` / `0.` and other zero-significand prefixes reach all non-negative (or non-positive)
    values (`0.1e3` is valid JSON = 100), so `-` is only dead when no non-positive value fits;
  - exponent states: values `{base*10^k}` with `k` any integer (`e`/`e+`/`e-`), or for exponent
    digits `D` the integers whose decimal representation starts with `D` (all non-negatives when
    `D` is all zeros), sign applied.
  - Integer schemas use `union_{m>=0} [P*10^m, (P+1)*10^m)` (no fraction/exponent).
  So the mask never offers a prefix that cannot finish in-bounds; e.g. `-` is dead for
  `minimum >= 1` (and for `exclusiveMinimum: 0`), `0` is dead for `[1000, 1999]`, `2` is dead for
  `[1000, 1999]` (but alive for `[10, 20]` via `20`), `2e2`/`1e3` are dead for `[0, 100]` while
  `101` is alive via `101e-1 = 10.1`. A number may only end (delimiter/`}`/`]`/EOF) when the
  exact value satisfies the bounds.
* **String code points and UTF-8**: `SMode::Str` tracks `chars` (code points completed), an
  explicit UTF-8 state (`Ground` / `Next{rem,min,max}` / `Cont(rem)` with E0/ED/F0/F4 range
  constraints, so overlongs, UTF-8 surrogates and >U+10FFFF are rejected), and an escape state
  with surrogate-pair tracking (`Unicode{rem,val}` → `SurrogateSlash` → `SurrogateU` →
  `UniLow{rem,val}`). A lone high/low surrogate is rejected; a valid pair counts as one code
  point. **Tightening vs round 129**: schema string values now accept only well-formed UTF-8
  and valid Unicode scalar escapes; previously any raw byte `>= 0x20` was accepted. Keys are
  unaffected (canonical schema literals). `chars` is capped at `maxLength` (or at `minLength`
  when no max) so the state/mask cache stays bounded for long strings.
* **`minProperties`/`maxProperties`**: the emitted-property count is carried in the object
  modes/frames (`KeyStart/KeyNext/Key/Colon/ObjAfter/ObjEnd/ObjVal`). `ObjEnd` is only reachable
  when `count >= minProperties`; keys can only start while `count < maxProperties`; after a
  value `,` is only allowed while `count < maxProperties` and another property remains; `}`
  requires the remaining declared properties to be optional and `count >= minProperties`.
* **`const` + `enum` numeric equality uses `Dec`** (so `1` == `1.0`), and type checking for
  `const`/`enum` was tightened: for `type: "integer"` the canonical literal bytes must be an
  integer literal, so `{"type":"integer","enum":[1.0]}` and `{"type":"integer","const":1.0}`
  are now 400 (round 129 accepted them and emitted `1.0` under an integer schema). `number`
  still accepts integer literals (`{"type":"number","const":7}` emits `7`).
* **Not done / limits**: `multipleOf`, `uniqueItems`, `pattern` remain 400 (not attempted;
  `multipleOf` could reuse the exact-decimal machinery, `pattern` would need a regex subset).
  `const` is scalar-only. Object/array `const`/`enum` values unsupported. Numeric bounds do not
  apply to `enum` values (combination rejected). Prefix reachability is over the number syntax
  only; `max_tokens` can still truncate a generation (general), and long leading whitespace can
  consume budget (general; observed once live, see below).

## Tests

`cargo test --release -p inferdna2-serve json_grammar::` → **32 passed; 0 failed** (26 existing +
6 new). `cargo test --release -p inferdna2-serve` → **74 passed; 0 failed; 0 ignored** + 1 ignored
doctest (`history.rs`); exit 0. (The 5 failures seen by another agent at 14:46 were the
mid-edit state before the new test expectations were fixed; the final tree is green.)

New tests (all in `json_grammar::tests`):

1. `schema_const_scalars_and_enum_intersection` — string/number/integer/bool/null consts;
   canonical-only bytes and escape-equivalent rejection (`"\u0061"`, `"\u0078"`); `const`+`type`
   for integer/number/boolean/string/null; `const`+`enum` intersection with numeric equality
   (`1` vs `1.0`, `2` vs `2.0`, `1.5` vs `1.50`); const as object property.
2. `schema_string_lengths_count_code_points` — 2..=4 cp: ASCII, raw multibyte (`é`, `東京`,
   `😀`), simple escapes, `\u00e9`, surrogate pairs, `\u0000`; exactly-1-cp and
   maxLength-0 cases; prefix pruning at the limit (no character or backslash can start once
   `maxLength` is reached); invalid raw UTF-8 (stray continuation, truncated, overlong 2/3/4-byte,
   UTF-8-encoded surrogate, >U+10FFFF) rejected with and without length bounds; byte-split
   multi-byte sequences advance as prefixes and complete on the final byte; lone/unpaired
   surrogates rejected; keys unaffected.
3. `schema_numeric_bounds_exact` — inclusive/exclusive integer ranges; integer dead prefixes
   (`0`, `3..9`, `-`) and live ones (`2`→`20`, `1`→`10..19`, `19`, `20`); number bounds with
   fractions/exponents (`0.5e2`, `1e2`, `10e1`, `1000e-1`, `101e-1` accepted; `2e2`, `1e3` dead);
   `exclusiveMinimum: 0` (`0`/`0.`/`0e` pruning); negative bounds; decimal boundaries
   (`0.5..=2.5`, `0.4999999999999999999999` rejected); open interval `(-1,1)`; **2^53+1 exactness**
   (`9007199254740993` accepts `…93`, `…93.0`, `9.007199254740993e15`, `…930e-1`; rejects `…92`,
   `…94`, `…92.99999999999999999999`, `…93.000000000000000001`; prefix `…92` is dead for both
   number and integer (appending a digit to integer `…92` yields `…920`..`…929`), while `…99` is
   alive for both (number: `…99` itself reaches the target; integer: append `3` → `…993`)); u64-max
   exact integer range; integer-bound normalization (`2.5..4.5` → 3..4, `exclusiveMinimum 2` →
   ≥3, `exclusiveMaximum 2` → ≤1, `exclusiveMinimum 2.5` → ≥3, `minimum 2.0` → ≥2); draft-04
   boolean exclusives (`minimum 5 + exclusiveMinimum true/false`, `maximum 1.5 +
   exclusiveMaximum true/false`, `exclusiveMinimum: false` alone = no-op); tightest-bound wins
   with both `minimum` and `exclusiveMinimum`; bounds on object properties with exact delimiter
   checks.
4. `schema_integer_bounds_match_oracle_and_reachability` — oracle test: 7 integer ranges
   `[-50,50]`, `[0,0]`, `[-10,-5]`, `[5,9]`, `[7,7]`, `[-1000,-999]`, `[1000,1999]` × all
   integers `-130..=130` (**1,827** comparisons `accepts_full == lo<=n<=hi`), prefix-of-accepted
   property, `-0` == 0, leading-zero/fraction/exponent/invalid rejected; `[1000,1999]` dead
   prefixes (`2,3,9,20,99,200,2000,19999`) and live prefixes (`1,10,19,100,199,1990,1999,1000,
   123,1234`); number oracle: 3 open/closed/half-open interval schemas × 26 sample literals
   (**78** comparisons) with prefix checks.
5. `schema_property_counts_min_max` — 2..=3 with required `a,d` and optional `b,c` (order,
   required, 4-property case rejected); `minProperties` 3 forces all optionals; min 1/max 1 allows
   `{a}` or `{b}` only; min 2/max 2 allows every 2-subset in order; nested outer/inner counts.
6. `schema_token_mask_new_constraints` — fake-vocab mask checks: const property only admits the
   canonical `"red"` literal; bounded integer 1..=9 admits only digits 1..9/whitespace and EOS
   only when complete, rejects `0`, `-`, `123`, `2148000`, `1.5`; string 1..=2 cp: initial
   tokens, after `"` (empty close rejected, content/escape allowed), after 1 char (close or one
   more char), after 2 chars (only close); integer 5..=9: only 5..9 can start, EOS exactly on
   completion; property counts: `{"a":1` cannot close and only offers `,`/`b`/`c`, after comma
   only b/c, after a,b only close (no comma), `{"a":1,"b":2,"` dead; minProperties 1 with
   optionals: `{}` rejected, close allowed after a's value, `{"b":2}` works.

Existing 26 tests (FSM/json_object fuzz, schema order/types/enums/arrays/nesting, token-mask
order/EOS, random valid instances + mutations, wrapper validation, unsupported/malformed — with
the newly supported keywords removed from the unsupported list and 40+ new malformed/conflict
cases added) all pass unchanged in substance.

## Live validation (Qwen3-0.6B-Q4_K_M)

Binary: `target/release/inferdna2.exe` rebuilt 14:47 from the current tree
(`cargo build --release -p inferdna2-cli --bin inferdna2`, exit 0). Server: `inferdna2 serve
models/Qwen3-0.6B-Q4_K_M.gguf --ctx 2048 --port 18132` under `gpu_lock.py 900`; own child only.
Script/log: `tools/ref/scan_work/r132_schema_live.py`, `tools/ref/scan_work/r132_schema_live.log`.
**79 checks, 77 ok, 2 failed (both from a single prompt; see below).** 16/16 unsupported/malformed
schemas → HTTP 400 with the expected message; 9/10 generation requests (incl. 1 streaming) ended
`finish_reason: "stop"` and satisfied every constraint; 1 request hit `max_tokens`.

Generation results (all values parsed from `choices[0].message.content` and checked):

| Case | Content | Checks |
|---|---|---|
| `const` + integer bounds | `{\n  "status": "ok",\n  "code": 200\n}` | `status == "ok"`, `code == 200` ∈ [200,299], order `status,code` |
| Unicode `const` | `{"label": "café", "n": 1}` | `label == "café"`; raw `"café"` bytes present in content (not `\u00e9`); `n ∈ [1,3]` |
| string min/max (`answer` 4-10, `capital` 2-12) | 130 spaces, `finish_reason: "length"` | **FAIL**: model emitted only leading whitespace for 128 tokens; no complete value, so no constraint violation, but the request did not produce JSON. Retry was blocked by GPU lock contention (`gpu_lock 150` timed out), so no confirmation whether prompt-specific; the grammar permits arbitrary leading whitespace before the root value (existing round-129 behaviour), so a model stuck on whitespace can consume the whole budget. Not caused by the length keywords (the same initial state/leading-ws rule applies to every object schema). |
| integer bounds | `{"population": 1234567, "rank": 1}` | population ∈ [1000000,3000000], rank ∈ [1,10], order |
| number bounds | `{"score": 1, "temperature": -10}` | score ∈ [0,1], temperature ∈ [-10,40], order |
| `minProperties`/`maxProperties` | `{"name": "Lena", "age": 28, "city": "New York"}` | 3 emitted props (2..=3), `name` required present, order, `age ∈ [1,120]`, strings 2-20 cp |
| `const` + `enum` + optional string | `{"answer": "yes", "confidence": 0.75}` | const `"yes"`, confidence ∈ {0.5, 0.75, 1.0}, optional `reason` omitted (allowed), order |
| exclusive bounds | `{"digit": 1, "ratio": 0.5}` | digit integer ∈ (0,10), 0 < ratio ≤ 1 |
| exactly 2 of 3 optional props | `{"a": 12, "b": 3456789}` | exactly 2 keys, subset of a,b,c, declaration order |
| streaming (`stream:true`) | 18 SSE chunks → `{"color": "green", "count": 2}` | color 3-8 cp, count ∈ [2,4], `finish_reason: "stop"` |

(Log console encoding renders `café` as `caf?`; the Python checks ran on the actual HTTP body:
`label == "café"`, `'"café"' in content`, `"\\u00e9" not in content` all passed.)

400s verified live (status 400 + message): `oneOf`, `pattern`, `format`, `multipleOf`,
`uniqueItems`, `$ref` (unsupported keyword + supported list in message); `minimum: true`;
`exclusiveMinimum: "5"`; `exclusiveMinimum: true` without `minimum`; `minLength` on integer;
`const` object; `const` + `minLength`; `minProperties` > declared; unsatisfiable integer bounds
`minimum 5, maximum 2`; `minLength 4 > maxLength 2`; `maxProperties` < required.

## Files

* `crates/inferdna2-serve/src/json_grammar.rs` — only production file changed (docs/semantics
  comment at the `json_schema` section, exact-decimal helpers, compiler, NFA state/step,
  reachability, tests).
* `tools/ref/scan_work/r132_schema_live.py`, `r132_schema_live.log` — live harness + output.
* `tools/ref/scan_work/r132_schema_report.md` — this report.

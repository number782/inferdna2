# Round 134 — `schema` task report: object/array combinators + regex extensions

Owner: `schema` (task-35). Base: HEAD `9936388`. Scope: `crates/inferdna2-serve/src/json_grammar.rs`,
`crates/inferdna2-serve/Cargo.toml` (+ the implicit `Cargo.lock` edge), and `tools/ref/scan_work/` tooling.
No commit made. No live/GPU/server tests were run (per instruction; root runs live later).

## 1. What landed

### 1.1 Object/array `anyOf` / `oneOf` / `allOf` (priority 1)

`json_grammar.rs` gained a `Node::Union { branches }` value node and a `SFrame::ChoiceEnd`
marker. `anyOf`/`oneOf` over object/array branches compile to a union of branch languages;
the existing config-set machine tries every branch when a value starts, drops dead branches on
the first incompatible byte, and `finish()` skips `ChoiceEnd` markers to resume the enclosing
continuation (nested unions, objects-in-arrays, arrays-in-objects all work). Declaration-order
emission, token-mask/prefix pruning and streaming are unchanged (the mask is still computed by
`SchemaConstraint`/`schema_allowed_tokens` from the same `Cfg` state; only the set of states grew).

* **`anyOf`**: union of the branch languages. A branch may be a scalar literal schema
  (`enum`/`const`/`boolean`/`null`), an object schema, an array schema, or a nested
  `anyOf`/`oneOf`. Literal branches are flattened into one `Node::Literals` (unchanged r133
  behaviour for all-literal unions); mixed literal/object/array branches share one `Node::Union`.
  Unconstrained scalar branches (`type: "string"/"number"/"integer"/"boolean"` without a literal
  set) are still rejected with 400.
* **`oneOf`**: union accepted **only when the branch languages are pairwise provably disjoint**;
  otherwise 400 `"may overlap"` (or `"overlap (value ...)"` for two literal branches). Ambiguous
  `oneOf` is never silently accepted. Disjointness is decided conservatively: `false` = proof of
  disjointness, `true` = may overlap (a false positive is a 400, never an ambiguous accept).
  Exact criteria:
  - literal vs literal: disjoint by mathematical value (`1` == `1.0` overlap; same as r133);
  - different JSON types (object vs array vs scalar literal) are disjoint;
  - object vs object: a value emitted by branch A is tested against branch B's **real
    JSON-Schema acceptance**: explicit `required` only (`required` absent = nothing required
    for this analysis), `additionalProperties` true/absent allows extra keys, `false` forbids
    them; `minProperties`/`maxProperties` apply. Disjoint when B requires a key A never emits,
    when a closed B forbids a key A is forced to emit, when A's emitted-size range and B's
    `minProperties`/`maxProperties` cannot agree, or when a key both branches force (or A
    forces and B also declares) has provably disjoint value schemas (different literals,
    different JSON types, disjoint string length ranges; numeric ranges/patterns are not
    analysed → treated as overlapping). Both directions are checked (a shared value may be
    emitted by A's closed grammar and accepted by B's open real semantics, or vice versa).
  - array vs array: disjoint when length ranges (`minItems`..`maxItems`) do not intersect, or
    item schemas are provably disjoint; if both allow 0 items they always overlap on `[]`.
    `uniqueItems` is ignored (conservative).
  - A branch that is itself an `anyOf`/`oneOf` union is expanded pairwise.
  - Validated by a brute-force oracle test (`schema_combinators_oneof_disjointness_oracle`):
    for 24 hand-picked object/array/literal branches (276 pairs) whenever `oneOf: [A, B]`
    compiles, every branch-emitted candidate value is checked against an independent real
    JSON-Schema acceptance oracle and must satisfy exactly one branch; the union grammar must
    emit exactly the union of the branch grammars.
* **`allOf`**: `intersect_nodes` over compiled branches (r133 scalar handling preserved):
  - objects: property set = union of declared properties in **first-appearance order**;
    per-property schemas are intersected (recursively via `intersect_nodes`, including
    object/array/union values); `required` = union (the documented absent-`required` deviation
    means a branch's declared properties count as required); `additionalProperties` = AND
    (false if any branch false); `minProperties` = max, `maxProperties` = min.
    A property that a closed (`additionalProperties:false`) branch does not declare can never
    be emitted: it is dropped when no branch requires it, and the merge is a 400
    (`unsatisfiable ... additionalProperties:false`) when some branch requires it. An optional
    property whose intersected schema is empty (unsatisfiable/incompatible, e.g. `string` ∩
    `integer`) is never emitted (dropped); an *unsupported* intersection (e.g. `enum` ∩
    constrained string) is a 400 even for optional properties (not silently dropped).
  - arrays: `items` intersected, `minItems` = max, `maxItems` = min, `uniqueItems` = OR;
    `uniqueItems` over merged object/array/union items is 400 as before; min > max is 400.
  - a branch that is a `Node::Union` is distributed: `(A|B) & rest = (A&rest) | (B&rest)`;
    a distributed branch whose intersection is empty/incompatible drops out of the union
    (e.g. `allOf: [anyOf[obj, arr], obj]` = `obj`); an unsupported branch intersection is 400;
    only if every branch fails is the merge a 400.
  - incompatible branch types (`object` vs `array` vs scalar) are 400 `incompatible types`.
  - nested `allOf` inside branches, and `anyOf`/`oneOf` in property/item schemas, work through
    recursion.
* **`not`**: still only literal exclusion from a literal result (`enum`/`const`/`boolean`/`null`,
  including `anyOf`/`oneOf`/`allOf` that resolve to a literal set). `not` against an
  object/array schema, or a non-literal `not`, is 400. **Bug fix:** object and array nodes now
  run `apply_not`; before r134, `"not"` on `type: "object"`/`"array"` was silently ignored
  (accepted and unconstrained). It is now a clear 400 (`only supported to exclude scalar
  literals...`), covered by tests.
* **Combinator sibling rules** (400, clear message): `anyOf` + `oneOf`; `allOf` + `anyOf`/`oneOf`
  (sibling; previously `allOf` silently ignored sibling `anyOf`/`oneOf` — fixed in r134); any
  combinator + any other constraint keyword (existing r133 rule). `title`/`description` are
  still ignored on any node; `not` is allowed on combinators.

### 1.2 Regex extensions (priority 2)

* **`\p{...}` / `\P{...}`** (outside and inside `[...]`): resolved through the cached
  `regex-syntax` crate (0.8.12, Unicode **16.0.0**) — `crates/inferdna2-serve/Cargo.toml` adds
  `regex-syntax = "0.8"`; `Cargo.lock` only adds the `"regex-syntax"` edge to
  `inferdna2-serve` (crate was already locked at 0.8.12 and already in the offline build graph
  transitively via `inferdna2-tokenizer` → `fancy-regex`; no version changes, no new downloads;
  `cargo check/test --offline` verified). `\P` is the complement over `0..=0x10FFFF` of the
  positive property class.
  Supported: general categories `L`, `Lu`, `Ll`, `Lt`, `Lm`, `Lo`, `N`, `Nd`, `Nl`, `No`, `P`
  (+ `Pc/Pd/Ps/Pe/Pi/Pf/Po`), `S` (+ sub-categories), `Z` (+ `Zs/Zl/Zp`), `M` (+ `Mn/Mc/Me`),
  `C` (+ `Cc/Cf/Cs/Co/Cn`), long aliases (`Letter`, `Uppercase_Letter`, `Lowercase_Letter`,
  `Titlecase_Letter`, `Modifier_Letter`, `Other_Letter`, `Number`, `Decimal_Number`,
  `Letter_Number`, `Other_Number`, `Punctuation`, `Symbol`, `Separator`, `Mark`, `Other`, ...),
  `\p{gc=...}` / `\p{General_Category=...}`, scripts (`\p{Script=Latin}`, `\p{sc=Greek}`, ...)
  and binary properties known to `regex-syntax` 0.8.12 (`\p{Alphabetic}`, `\p{White_Space}`,
  `\p{ASCII}`, ...). Everything `regex-syntax` accepts for `\p{...}` is an exact Unicode
  code-point set; unknown/invalid names (`\p{NoSuchProperty}`, `\p{}`, `\p{L!}`, unbraced
  `\pL`, unterminated `\p{`) are 400 with specific messages.
  Property escapes cannot be character-range endpoints (`[a-\p{L}]`, `[\p{L}-z]` → 400
  `range endpoints`); a trailing literal `-` (`[\p{L}-]`) is still accepted.
* **`\b` / `\B`** (outside classes): ASCII `\w = [A-Za-z0-9_]` (ECMA-262), evaluated as a
  zero-width assertion from the code points on both sides; string start/end count as non-word.
  `\b` inside a class is backspace U+0008 (ECMA-262); `\B` inside a class is 400. Quantifiers
  directly after `\b`/`\B` are rejected like after anchors.
  Implementation: NFA states after a code point are now the *raw* character-transition targets;
  `\b`/`\B` are `RTrans::Boundary { word_boundary, to }` edges evaluated during the position
  closure from `PatState::prev_word` and the next code point's word-ness (non-word at end of
  string). Liveness pruning ignores boundary conditions (over-approximation: never prunes a
  valid completion); exact deadness is caught as soon as a character step yields no target
  state, so dead prefixes such as `"cat "` in `^\bcat\b$` are pruned. Multi-byte pending ranges
  are all >= U+0080 → non-word.
* **Latent UTF-8 pruning bug fixed**: `utf8_pending_range` shifted raw continuation bytes
  (`0x80..=0xBF`) instead of their 6-bit payload (`b & 0x3F`), under-approximating the possible
  code-point range for 3/4-byte sequences (e.g. `E2 85 A7` = U+2167 was outside the reported
  range). That could wrongly prune a valid prefix (a soundness bug) for narrow patterns such as
  `^\p{Nl}$` on `"Ⅷ"`. Fixed for `Utf8::Next` and `Utf8::Cont` and covered by tests (`"Ⅷ"`,
  `\p{L}` on `日本語`); all pre-existing regex/format pruning tests still pass.
* **Not supported (still clear 400; blockers documented in the file header and here):**
  - **Backreferences** `\1`..`\9` and `\k<name>`: 400 `backreferences ...` / `named
    backreferences ...`. Blocker: captures make the language non-regular; a single-pass NFA
    cannot decide whether a prefix is extendable to a match without tracking capture contents
    (unbounded), so exact prefix pruning / constrained decoding cannot be guaranteed.
  - **Lookahead** `(?=...)` / `(?!...)`: 400 `unsupported group construct`. Blocker: the engine
    is a one-pass NFA; a lookahead requires intersecting the suffix language at the current
    position with the lookahead automaton while still matching the continuation (product
    construction). Accepting it without that would either drop the lookahead (unsound: allow
    strings violating the pattern) or prune only by the lookahead (unsound: reject prefixes
    whose continuation cannot satisfy both).
  - **Lookbehind** `(?<=...)` / `(?<!...)`: 400 `unsupported group construct`. Blocker: needs a
    reverse automaton / tracking of the already-consumed prefix (unbounded lookbehind); state
    stores only forward NFA sets.
  - Flags (`(?i)`, `(?m)`, ...), named groups (`(?<name>...)`, `(?P<...>)`), atomic groups
    (`(?>...)`), conditionals: 400 `unsupported group construct`.
  - Lazy/stacked quantifiers (`a*?`, `a**`) remain 400 as in r133; lazy quantifiers are
    language-equivalent and could be enabled trivially later, but the r133 400 matrix is kept.
  - Empty classes `[]`/`[^]`, `MAX_REGEX_LEN = 1024`, `MAX_REGEX_STATES = 4096`,
    `MAX_REGEX_REPEAT = 64` unchanged.

## 2. Supported / rejected matrix (quick reference)

### Object/array combinators

| Construct | Status |
|---|---|
| `anyOf` over scalar `enum`/`const`/`boolean`/`null` | supported (r133; literal union) |
| `oneOf` over scalar literals | supported iff pairwise disjoint by value (r133) |
| `anyOf` over object and/or array branches (incl. mixed literal+object+array, nested `anyOf`/`oneOf`) | **supported (r134)** union; branches tried at value start |
| `oneOf` over object/array branches | **supported only when pairwise provably disjoint**; else 400 `may overlap` (literal pair: `overlap (value ...)`) |
| `anyOf`/`oneOf` with unconstrained scalar branch (`type: string/number/integer/boolean/null` without literal set) | 400 `only supported when every branch ...` |
| `anyOf` + `oneOf` siblings; `allOf` + `anyOf`/`oneOf` siblings | 400 `cannot combine` |
| combinator + other constraint keyword (`type`, `properties`, `items`, numeric/string bounds, ...) | 400 `cannot be combined` (r133) |
| `allOf` scalar (literals, strings, numbers/integers, multipleOf, boolean/null) | supported (r133) |
| `allOf` objects | **supported (r134)**: prop union first-appearance order, per-prop intersection, required union, ap AND, min/max tight; closed-branch forbidden required → 400; empty optional prop dropped; unsupported prop intersection → 400 |
| `allOf` arrays | **supported (r134)**: items intersection, minItems=max, maxItems=min, uniqueItems=OR |
| `allOf` with an `anyOf`/`oneOf` branch | **supported via distribution** `(A|B)&rest`; empty branch drops; unsupported → 400 |
| `allOf` incompatible branch types (`object` vs `array` vs scalar) | 400 `incompatible types` |
| `allOf` + `not` | 400 on object/array results (`only supported to exclude scalar literals`); literal results work as r133 |
| `not` on object/array (or on a structural union), non-literal `not` | 400 (fixed: was silently ignored on object/array before r134) |
| `not` excluding literals from `enum`/`const`/`boolean`/`null`/literal union | supported (r133; unsatisfiable if all removed) |
| `oneOf` overlapping literal branches | 400 `overlap (value ...)` (r133) |
| `oneOf` scalar literal + object/array/literal-other-type | supported iff disjoint by type/value |
| `enum`/`const` object or array values | 400 (r133) |
| schema-valued `additionalProperties`, tuple/array `items` | 400 (r133) |
| `uniqueItems` on arrays of objects/arrays/union items (incl. after `allOf`) | 400 `only supported for arrays of scalar items` |
| `$ref`, `$defs`, `nullable`, `default`, `prefixItems`, `contains`, `propertyNames`, `if`/`then`/`else`, ... | 400 `unsupported schema keyword` (r133) |
| object/array merge not representable (closed-branch required conflict, min/max conflict, unsupported prop intersection, incompatible branch types, union distribution with unsupported branch) | 400 with clear message |

Notes / conservative limitations of the r134 combinators:
* `oneOf` may reject a genuinely disjoint pair when disjointness is not provable by the criteria
  above (numeric range disjointness, pattern/format disjointness, `uniqueItems` effects, and
  optional-key schema compatibility are ignored). `true` means "not provably disjoint"; the
  brute-force oracle test checks the other direction (no compiled `oneOf` accepts an ambiguous
  emitted value over the branch family).
* Object property emission order for `allOf` is first appearance across branches. JSON object
  member order is semantically irrelevant in JSON Schema, so this is sound; it is not a merge
  of the branches' declaration orders.
* `allOf` object with closed branch: properties not declared by that branch are never emitted
  (dropped if optional, 400 if required by another branch). The documented r133 deviation
  ("required absent ⇒ all declared properties mandatory") participates in the `required` union,
  so a branch with `required` absent plus a closed branch that does not declare those properties
  is a 400 rather than silently changing that branch's emission policy.
* No schema-valued `additionalProperties`, `patternProperties`, `propertyNames`, tuple `items`,
  `contains`, `$ref`, conditional/dependent keywords; no `not` over object/array.

### Regex

| Construct | Status |
|---|---|
| literals (incl. non-ASCII), `.`, `* + ? {m} {m,} {m,n}` (<=64), classes `[a-z]`/`[^...]`, `|`, `(...)`/`(?:...)`, `^`, `$`, `\d \w \s \D \W \S`, `\n \r \t \f \v \0`, `\xHH`, `\uHHHH`, escaped metacharacters | supported (r133) |
| `\p{...}` / `\P{...}` outside & inside classes | **supported (r134)** general categories + aliases + `gc=` + scripts + binary props via `regex-syntax` 0.8.12 / Unicode 16.0.0 |
| `\b` / `\B` outside classes | **supported (r134)** ASCII `\w`, string ends non-word, zero-width; anchored/unanchored |
| `\b` inside a class | backspace U+0008 (ECMA-262) |
| `\B` inside a class | 400 `unsupported escape '\B' in pattern class` |
| `\p{...}` as class range endpoint (`[a-\p{L}]`, `[\p{L}-z]`) | 400 `range endpoints`; trailing `-` literal (`[\p{L}-]`) allowed |
| invalid `\p` syntax/name (`\pL`, `\p{`, `\p{L!}`, `\p{}`, `\p{NoSuchProperty}`) | 400 with specific message |
| lookahead `(?=)`, `(?! )`; lookbehind `(?<=)`, `(?<!)` | 400 `unsupported group construct` (blocker above) |
| backrefs `\1`..`\9`, `\k<name>` | 400 `backreferences` / `named backreferences` (blocker above) |
| flags `(?i)`, named groups `(?<x>)`, atomic `(?>`, conditionals | 400 `unsupported group construct` |
| lazy/stacked quantifiers `a*?`, `a**` | 400 (r133; kept) |
| empty classes `[]`/`[^]`, patterns > 1024 chars, automata > 4096 states, repeat count > 64 | 400 (r133) |

## 3. Tests

New unit tests (12) in `json_grammar.rs` (all under `mod tests`):
1. `schema_combinators_object_anyof` — object anyOf branches, optional props, single branch, mixed literal/object/array.
2. `schema_combinators_object_oneof_disjoint` — discriminator, required-key disjointness, closed-object key disjointness, value-schema disjointness (integer vs string), mixed literal/object, `maxProperties` disjointness, closed-vs-open disjointness, conservative rejection of ambiguous closed/open pairs.
3. `schema_combinators_object_allof` — property union/order, per-property intersection, optional props, `additionalProperties:false` drop, min/maxProperties tightening, both-closed merge, absent-`required` deviation, optional empty/incompatible prop drop.
4. `schema_combinators_array_anyof_oneof` — array anyOf, prefix deadness, oneOf by length / item literal / item type, single branch.
5. `schema_combinators_array_allof` — items intersection + min/max tightening, uniqueItems OR, nested anyOf items distribution, single branch.
6. `schema_combinators_object_array_errors` — 400 matrix (overlap cases, no-required open objects, optional shared key, array overlap/empty-array overlap, literal overlap message, sibling combinators, unconstrained scalar branch, incompatible allOf types, required property intersection unsat, closed-branch required conflict, minProperties/maxProperties conflicts, array min>max, uniqueItems merged objects, `not` on object/array/union/allOf-object, `not` non-literal).
7. `schema_combinators_object_array_mask_and_streaming` — token mask/pruning/EOS at each state of a oneOf object schema with a custom vocab (both branches alive during the discriminator, branch deadness, integer prefix, `}` vs EOS, branch b path).
8. `schema_combinators_oneof_disjointness_oracle` — brute-force soundness check: 24 object/array/literal branches → 276 pairs; compiled `oneOf` pairs: every candidate emitted by any branch must be accepted by exactly one real branch (independent oracle) and the union grammar must emit exactly the branch languages.
9. `schema_combinators_simulated_generation` — random masked walks (`fake_vocab`) for oneOf/anyOf/allOf object/array schemas: mask never dead-ends, EOS iff complete, emitted JSON satisfies the intended semantics.
10. `schema_pattern_unicode_property_escapes` — every required general category (L/Lu/Ll/Lt/Lm/Lo, N/Nd/Nl/No, P, S, Z, M, C), `\P`, long aliases, `gc=`/`General_Category=`, scripts, binary props, usage in classes, non-ASCII raw/pending UTF-8 prefix pruning, invalid property/syntax/range endpoint 400s.
11. `schema_pattern_word_boundaries` — anchored/unanchored `\b`/`\B`, ASCII word-ness next to non-ASCII (`é`), standalone `\b`/`\B`, `^\B.`, `^\b\w+\b$`, dead-prefix pruning, `[\b]` backspace, alternation.
12. `schema_pattern_lookaround_and_backrefs_rejected` — explicit 400 matrix + blocker messages.

Existing tests updated where r134 changed intended behaviour (all other r133 tests unchanged and green):
* `schema_pattern_unsupported_constructs`: `\b`/`\B`/`\p{L}` no longer unsupported; `\1` now expects `backreferences`; added `(?<x>)`, `(?>a)`, `\9`, `\k<x>`, `[\B]`, `[a-\p{L}]`.
* `schema_combinators_anyof_oneof`: `anyOf:[{type:"object",properties:{}}]` is now valid; replaced the "non-literal branch" case with an unconstrained-scalar-branch case.
* `schema_combinators_allof_not`: removed the two "object/array merging is not supported" 400 cases (now positive tests); rest unchanged.

Commands run (release, `--offline`; logs under `tools/ref/scan_work/`):
* `cargo test --release -p inferdna2-serve json_grammar --offline` → **58 passed, 0 failed, 0 ignored** (58 filtered out; r133 baseline was 46) — `r134_schema_json_grammar_tests.log`.
* `cargo test --release -p inferdna2-serve --offline` → **116 passed, 0 failed, 0 ignored**, 1 doc-test ignored (r133 baseline 98; +12 `json_grammar` from this task; the rest are concurrent serving-round tests in the same crate) — `r134_schema_serve_tests.log`.
* `cargo test --release --workspace --offline` → **0 failed** across all crates: `inferdna2-engine` 62 passed / 25 ignored (GPU/ignored tests not run), `inferdna2-gguf` 10, `inferdna2-model` 3, `inferdna2-serve` 116, `inferdna2-tokenizer` 11, `inferdna2-cli` 0, `inferdna2-vulkan`/`inferdna2-kernels` 0; 1 doc-test ignored — `r134_schema_workspace_tests.log`.
* `python -m py_compile tools/ref/scan_work/r133_schema_live.py` → OK.
* During concurrent edits by the `serving`/`muse`/`mtp` teammates (session.rs/server.rs broke transiently), `json_grammar` tests were also run in a temporary isolated harness against the same `json_grammar.rs` (`r134_schema_harness_tests.log`, 58 passed); harness removed after the real workspace tests went green. The real `cargo` logs above are the authoritative evidence.
* No inferdna2/GPU/live server tests were run.

## 4. Remaining blockers / caveats

1. **Lookaround and backreferences remain unsupported** (400 with explicit messages) — see §1.2 for
   the precise blockers. They are not silently accepted and never mis-constrain.
2. **`oneOf` is conservative**: some genuinely disjoint object/array pairs are rejected (no
   numeric-range/pattern/format disjointness, `uniqueItems` ignored, optional-key schema
   compatibility ignored). This can only cause a 400, not an ambiguous accept; the oracle test
   covers the soundness direction for a family of 24 branches.
3. **`allOf` object merge scope**: no schema-valued `additionalProperties`, no
   `patternProperties`/`propertyNames`; property declaration order is first-appearance, not a
   merge of branch orders; unsupported per-property intersections (e.g. `enum` ∩ constrained
   string/number/integer) are 400 even for optional properties; optional properties with an
   empty intersection are silently never emitted (sound subset; documented).
4. **`not`** still unsupported against object/array/union-of-structural schemas (400); only
   literal exclusion from literal results.
5. **Regex**: no flags, named groups, atomic groups, conditionals, lazy quantifiers, or
   `\p`/`\P` as range endpoints. `regex-syntax` 0.8.12 property names/tables are Unicode 16.0.0;
   ECMA-262 property-name/version details may differ slightly (we accept the regex-syntax set;
   unknown names are 400).
6. **`uniqueItems`** for objects/arrays (including via `allOf` merge) remains unsupported.
7. A concurrent `serving`-owned change to `crates/inferdna2-serve/src/server.rs`/`session.rs`/
   `history.rs` shares the crate build; final workspace tests above ran with those edits
   present and were green. `r133_schema_live.py` was updated for two r134 message/behaviour
   changes (see below); root should still run it live.

## 5. Files changed / added

Tracked:
* `crates/inferdna2-serve/src/json_grammar.rs` — all feature code, header docs, tests
  (`+2568 / -126` vs HEAD; `Node::Union`, `SFrame::ChoiceEnd`, object/array combinator
  compilation + `intersect_nodes`/`merge_objects`/`merge_arrays`/`nodes_overlap`/`objects_overlap`/
  `arrays_overlap`, regex `\p`/`\P`/`\b`/`\B` + `regex-syntax` property tables, `utf8_pending_range`
  fix, `apply_not` on object/array, updated docs/tests).
* `crates/inferdna2-serve/Cargo.toml` — `+ regex-syntax = "0.8"`.
* `Cargo.lock` — `+ "regex-syntax"` under `inferdna2-serve` only (no version/checksum changes; offline
  resolution verified; `regex-syntax 0.8.12` was already in the lock and in the offline cache).

`tools/ref/scan_work/` (git-ignored working area, untracked):
* `r133_schema_live.py` — updated stale 400 expectations: `pattern-backref` now expects
  `backreferences`; replaced `allOf-object` ("object/array merging is not supported") with
  `allOf-incompatible` (400 `incompatible types`) and added `oneOf-object-overlap` (400 `may overlap`).
  Syntax checked with `py_compile`; not run live here.
* `r134_schema_report.md` — this report.
* `r134_schema_json_grammar_tests.log`, `r134_schema_serve_tests.log`,
  `r134_schema_workspace_tests.log`, `r134_schema_harness_tests.log` — captured logs.

No other tracked files were edited by this task; no commit was made.

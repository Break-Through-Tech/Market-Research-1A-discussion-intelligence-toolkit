# Unified workflow validation — December 5, 2026

This record describes the unified-only preparation/publication snapshot. #35 was subsequently merged; [the contributor-integration record](final-contributor-integration.md) supersedes its unavailable-discourse/numeric-theme observations and records the later full-component run, metric discrepancy and changed quotation repetition counts.

Worktree branch `rohan/unified-final-demo` was prepared separately from PR #34, then fast-forwarded to main merge commit `aebc214573777956939b61b91fdfdb938ffec9b8`. Under the user's later conditional authorization, #34 was merged with its reviewed head unchanged and green CI. No issue or redundant PR was closed. The unified change targets main directly. [The separate #34 review](pr34-merge-review.md) records the merge conditions and remaining boundaries.

## Changes

- `runtime.py`: explicit optional-component assembly from trusted manifests, package/artifact/encoder checks, visible partial failures and existing provider factories.
- CLI: compatible existing input/query/bundle behavior plus `--trusted-models`, `--retrieval`, `--llm`, `--llm-model` and fresh `--output-dir` reports/receipt.
- `examples/final_demo.py`: calls the same CLI, with reference/offline defaults. CI adds this offline demonstration.
- `examples/prepare_final_models.py`: actual fitting/export using Gia's existing official loader/scorer/embedder, separate from analysis. It preserves source/encoder/package/artifact provenance. Both model choices are explicit; no final choice is assumed.
- `report_evaluation.py`, `examples/evaluate_unseen.py`, frozen plan/source metadata: existing retrieval evaluator, objective source/quotation checks and blank human worksheets.
- New integration tests and portable guides. Owner classifier, topic adapter/naming, scorer, embedder, pipeline, report renderer and synthesis implementations remain unchanged.

## Commands and observed results

The final publication pass on the reconciled main base passed **308 tests, no skips**, with the same one known constant-input warning (13.93 s). Scoped Ruff lint and format checks passed (44 Python files), the default core-only demo generated all four outputs, and wheel/sdist builds succeeded. The commands below also retain earlier preparation-stage observations, rather than relabeling them as the final pass.

| Command/check | Observed result |
|---|---|
| Baseline full suite on this branch before added tests | 283 passed, one existing constant-input Spearman warning (15.80 s) |
| `uv sync --locked`; `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --offline pytest -q -ra` | **305 passed, no skips**, same warning (12.41 s), after optional dependencies were removed; includes the final missing-backend transparency test |
| Full suite with optional dependencies present | 304 passed, same warning (17.11 s) |
| `uv run --offline ruff check src/discussion_intelligence tests/integration examples` | Passed |
| `uv run --offline ruff format --check src/discussion_intelligence tests/integration examples docs/final-demo.md docs/unseen-evaluation.md` | Passed; 46 files at this check |
| `uv run --offline python examples/final_demo.py --output-dir <new directory>` | Passed with core dependencies only; no model download or API key, four reproducible output files |
| Core-only CLI requesting the actual model manifest and semantic retrieval | Missing sentence-transformers explicitly reported; reports/receipt still generated with extractive/TF-IDF fallback |
| `uv build` | Wheel and source distribution built; runtime/evaluation modules included; model/data snapshots excluded |
| Installed wheel, isolated import path, actual manifest | Trained clustering/civility/semantic retrieval through the real CLI; same 21-utterance source and probability within numeric tolerance |
| `git diff --check` | Passed |

Core tests mock model/provider interfaces and do not use a live archive, SDK endpoint or encoder download. Synthetic component tests establish configuration/fallback/grounding behavior only. Existing repository-wide legacy lint failures are outside these scoped passing checks; no global-clean claim is made.

Publication replay used `uv sync --locked --extra embeddings --extra corpora`, then the documented offline `examples/evaluate_unseen.py` command against the unchanged source/plan and corrected manifest. It reproduced both retrieval metric sets and all six source/quotation audits. The newly built wheel was installed with `uv pip install --offline --no-deps --target <fresh directory> dist/discussion_intelligence_toolkit-0.1.0-py3-none-any.whl`; isolated Python (`-I`) loaded that installed package outside the checkout and invoked its CLI on the real unseen export. Actual clustering/civility/semantic retrieval/extractive synthesis were available, discourse was unavailable, P(civil) was 0.5601930022239685, and canonical/manifest/source-code receipt hashes matched. No model was refitted or live LLM called during this publication replay.

All 18 files in the final diff were reviewed (the pre-publication worktree contained 16, plus the requested worksheet and current matrix). The review covered correctness, optional-failure behavior, backward compatibility, attribution, portable commands, secrets/personal paths, network opt-ins, generated outputs and artifact sizes. No contributor model, pipeline, report renderer or provider implementation changed; no dependencies were added. Only small text/source files are included. Fitted artifacts, full discussion snapshots, environments, temporary outputs and credentials remain outside the diff. The original checkout's unrelated untracked user files were preserved.

The publication review added regressions for a corrupt clustering pickle with a matching checksum, provenance spoofing, an embedded encoder with missing verified files, and model-override receipt provenance. It also bounded manifest reads to 1 MiB before parsing. The 25 new cases cover complete configured assembly, exact manifest/encoder checks, version mismatch, path containment, tampering/missing files, safe pre-deserialization rejection, missing-model fallback, output preservation/checksums, mocked provider initialization/grounded output and blank human fields. Missing evaluator backends are explicitly recorded and warned about rather than silently counted as a completed comparison. Credential-bearing SDK exception text is omitted. Existing reference/canonical/bundle CLI and distribution tests continue to pass.

## Actual model preparation and inference

The [documented preparation command](final-demo.md#prepare-actual-fitted-artifacts-separately) was executed using the prior legitimate CGA-CMV download and cached MiniLM snapshot. No network or model fitting occurs during subsequent analysis. Gia's unchanged scorer fit all **4,089** filtered official train conversations with C=0.0003; dev/test were not used to retune it.

| Artifact/environment | Actual value |
|---|---|
| Encoder | `sentence-transformers/all-MiniLM-L6-v2` |
| Pinned local revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Encoder safetensors SHA-256 | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| Newly exported candidate bundle | **23,122 bytes**; SHA-256 `9a9d5aa238fbef77f5d1e2f86e343394ca58f17576ba02976dfdcbac4acc7930` |
| Corrected complete manifest SHA-256 | `720db9a85880d2ecf7701f3e04439ea4dc250a111302d8cb9f5536cd3a43b7b0` |
| Existing Franceli K-Means SHA-256 | `33737162a3aa6a5d032a728146296a41f2abea66f8dd94dcd840803b4fe39955` |
| Versions required by manifest | NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, sentence-transformers 5.7.0, Transformers 5.22.2, Torch 2.15.0, joblib 1.6.0, huggingface-hub 2.4.0 |
| Preparation | Python 3.12.15, CPU/four Torch threads; source commit and owner/preparation code hashes plus corpus hashes recorded |

The manifest checks the entire local encoder inventory and stores its configuration/tokenizer/pooling hashes too. Encoder files remain outside the wheel. This is a new export with an explicit candidate name; it is not expected to have the previous session's bundle hash/byte count. The earlier official MiniLM ROC-AUC reproduction is historical evidence in the ingestion validation record; no new test-set tuning or new held-out model-accuracy claim is made here.

The final provenance assertion caught a missing preparation-script fingerprint in the first generated manifest. The preparation metadata was corrected, then the actual fitting/export command was rerun. The corrected run reproduced the same fitted bundle **byte-for-byte** and verified the current preparation script and lockfile hashes. ConvoKit's preparation version is separately recorded. The source commit identifies the branch base; source-file fingerprints capture the uncommitted preparation work being reviewed.

Actual local-export run (`1f3m4r7`, optional query supplied): 21/21 topic assignments, civility **0.5601930022239685**, semantic retrieval and extractive synthesis available. Actual URL run (`https://redd.it/1f3ocko`, query omitted): 11/11 topic assignments, civility **0.6328433156013489**, centroid-ranked semantic retrieval available. These are experimental CMV-trained conversation probabilities, not validated civility labels for those subreddits. Per-comment argument quality remains empty. Discourse stays unavailable and topic IDs numeric while Franceli's work is pending.

Both paths generated JSON, Markdown, canonical input and a run receipt through the same CLI. Hashes, actual component availability and original quotation/source identity were verified. The live URL run used a verified local CA bundle; no TLS bypass or arbitrary URL fetching was added.

## Evaluation and human boundaries

The [frozen unseen pilot](unseen-evaluation.md) used two new discussions and six prospectively frozen queries. Existing TF-IDF Recall@1/3/5 was 0.875/0.875/0.875; semantic retrieval was 0.5/0.5/0.75 on four agent-drafted positive relevance proposals. No-answer abstention was 0/2 for both. The case pack was not changed after ranking inspection. These are draft-label diagnostics, not an independent human benchmark or a general ranking claim.

The strengthened final audit passed **96 evidence-record checks and 30 per-report claim-citation checks** with zero exact repeated main-body quote blocks. The two source IDs were absent from the cached full Coarse Discourse conversation inventory; their subreddits also differ from the CMV civility source. This does not claim proof of absence from every encoder's upstream pretraining data. Human semantic relevance, usefulness, factual support and redundancy remain **unrated**, with zero completed human judgments. The worksheets and review protocol are ready; no human score is fabricated.

## Coordination and local outputs

Gia was sent [the concrete choice request](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/22#issuecomment-7443204392). Approval remains pending. Model selection is explicit/provisional, with MiniLM and MPNet preparation options. Franceli's discourse/readable-topic work and Aisha's live Gemini validation are accepted through existing interfaces once published. No live LLM request was executed; provider tests used mocks.

Temporary session outputs remain outside Git: the corrected `models-reproducible/models.json` and `civility.joblib`, `trained-run/`, `url-run/`, core-only runs, `installed-verified-run/` and `evaluation-reproducible/` (reports, canonical sources, automated results and blank human CSVs). Their runtime paths are intentionally not hardcoded here; the guides show how to create a fresh portable root. The compact `examples/unseen-evaluation-summary.json` preserves actual metric/source/component evidence without raw comments or author handles. No credentials, personal directory layouts, full public-discussion exports, fitted bundles or weights are included in the proposed changes.

Remaining decisions: Gia's final civility choice/approved artifact release; Franceli's real discourse and readable themes; Aisha's live-provider evidence; independent human pilot reviews. #34 is merged; the unified demonstration is submitted separately for review and is not authorized for automatic merging. See the [current readiness matrix](final-delivery-readiness.md) and [accessible blank human worksheet](human-evaluation-worksheet.md). Refresh CI/release checks after owner contributions land.

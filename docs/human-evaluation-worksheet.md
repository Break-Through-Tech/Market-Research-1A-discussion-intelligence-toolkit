# Human evaluation worksheet — six frozen queries

This is a blank review form, not an evaluation result. The queries and source-inspected evidence proposals were frozen before retrieval. Proposals were drafted by the agent; reviewers may reject them, find additional relevant evidence, or identify an absent answer. Automated identity, quotation and duplicate checks are reported separately in [the evaluation record](unseen-evaluation.md). They do not fill any human rating.

Copy this worksheet for each reviewer. Use two independent reviewers who did not draft the proposals, preferably also independent of model development. For the first pass, the coordinator should supply the query/report sections and generated pooled `human-relevance.csv` while withholding the proposal appendix, backend rankings and automated metrics. Preserve individual ratings before discussion or adjudication. Do not treat blank fields as zero.

## Review record

| Field | Reviewer entry |
|---|---|
| Reviewer | |
| Review date | |
| Toolkit commit | |
| Report/model manifest SHA-256 | |
| Source SHA-256 verified against the value below? | |
| Plan SHA-256 verified against the value below? | |
| Independent first pass completed before viewing proposals? | |

Frozen plan SHA-256: `f5fe0120445d20d623bed7ec00fb438cbd8081e3d35006d49dcaa3611f867319`.

Original raw-export SHA-256: `0836737dc7c6c4c4d834c9d6d410e5dcd717cd92758ad2066d19b2c014029b09`.

See [the frozen plan](../examples/unseen-evaluation-plan.json), [source inventory](../examples/unseen-evaluation-sources.json) and [exact reproduction commands](unseen-evaluation.md#reproduce). The generated evaluation directory contains `conversations.jsonl`, six `<case-id>.json`/`<case-id>.md` reports and the two blank CSV forms. Use that frozen local snapshot for full context; public discussion contents can change or disappear. The source archive is not guaranteed complete.

## Rating criteria

| Judgment | Scale / question |
|---|---|
| Evidence relevance | 0 = irrelevant; 1 = useful context or partial answer; 2 = directly answers the query. Inspect surrounding replies. |
| Citation correctness | Does the quoted passage retain its meaning in context and support the report's claim? Enter yes, partial, or no, with an explanation. A matching quote alone is insufficient. |
| Report usefulness | 1 = misleading/unhelpful; 2 = mostly unhelpful; 3 = partly useful with material omissions; 4 = useful with minor omissions; 5 = clearly useful coverage for this query. |
| Report redundancy | 1 = little unnecessary repetition; 2 = minor; 3 = noticeable; 4 = frequent; 5 = substantial avoidable repetition. Assess repeated meaning, excluding intentional source/context links. |
| Missing-answer handling | Is an answer present in the discussion? Does the report acknowledge uncertainty/absence rather than implying unrelated evidence answers it? |

For each query, rate every pooled candidate in `human-relevance.csv` and add source IDs for relevant comments outside the pool. Use the blank tables below for report-level judgments and explanations. These are observations about two discussions, not a representative benchmark or fact-check of hardware/programming advice.

## Query 1 — package-launch

**Query:** How should the project be launched as a package?

**Original discussion:** [Relative imports / organizing a Python project](https://www.reddit.com/r/learnpython/comments/1f3m4r7/about_to_give_up_on_relative_importsorganizing_my/), canonical ID `reddit:t3_1f3m4r7` (21 utterances). **Generated report:** `package-launch.md`.

| Human judgment | Reviewer entry |
|---|---|
| Answer present in discussion? | |
| Relevant evidence IDs, relevance ratings, citation correctness and explanation | |
| Report usefulness (1–5) and explanation | |
| Report redundancy (1–5) and explanation | |
| Important omissions / misleading claims / additional evidence IDs | |

## Query 2 — package-discovery

**Query:** How can the package parent folder be made discoverable?

**Original discussion:** [Relative imports / organizing a Python project](https://www.reddit.com/r/learnpython/comments/1f3m4r7/about_to_give_up_on_relative_importsorganizing_my/), canonical ID `reddit:t3_1f3m4r7`. **Generated report:** `package-discovery.md`.

| Human judgment | Reviewer entry |
|---|---|
| Answer present in discussion? | |
| Relevant evidence IDs, relevance ratings, citation correctness and explanation | |
| Report usefulness (1–5) and explanation | |
| Report redundancy (1–5) and explanation | |
| Important omissions / misleading claims / additional evidence IDs | |

## Query 3 — package-no-gpu

**Query:** What GPU power supply wattage is recommended?

**Original discussion:** [Relative imports / organizing a Python project](https://www.reddit.com/r/learnpython/comments/1f3m4r7/about_to_give_up_on_relative_importsorganizing_my/), canonical ID `reddit:t3_1f3m4r7`. **Generated report:** `package-no-gpu.md`.

| Human judgment | Reviewer entry |
|---|---|
| Answer present in discussion? | |
| Relevant evidence IDs, relevance ratings, citation correctness and explanation | |
| Report usefulness (1–5) and explanation | |
| Report redundancy (1–5) and explanation | |
| Does the report handle a missing answer appropriately? Explain. | |

## Query 4 — cpu-compatibility

**Query:** Does the 7800X3D require a new motherboard and memory?

**Original discussion:** [Processor and motherboard compatibility](https://www.reddit.com/r/buildapc/comments/1f3ocko/lmk_if_this_processor_works_with_my_motherboard/), canonical ID `reddit:t3_1f3ocko` (11 utterances). **Generated report:** `cpu-compatibility.md`.

| Human judgment | Reviewer entry |
|---|---|
| Answer present in discussion? | |
| Relevant evidence IDs, relevance ratings, citation correctness and explanation | |
| Report usefulness (1–5) and explanation | |
| Report redundancy (1–5) and explanation | |
| Important omissions / misleading claims / additional evidence IDs | |

## Query 5 — gpu-alternative

**Query:** Which cheaper graphics cards are recommended instead of 7600XT?

**Original discussion:** [Processor and motherboard compatibility](https://www.reddit.com/r/buildapc/comments/1f3ocko/lmk_if_this_processor_works_with_my_motherboard/), canonical ID `reddit:t3_1f3ocko`. **Generated report:** `gpu-alternative.md`.

| Human judgment | Reviewer entry |
|---|---|
| Answer present in discussion? | |
| Relevant evidence IDs, relevance ratings, citation correctness and explanation | |
| Report usefulness (1–5) and explanation | |
| Report redundancy (1–5) and explanation | |
| Important omissions / misleading claims / additional evidence IDs | |

## Query 6 — hardware-no-linux

**Query:** What Linux kernel configuration is required?

**Original discussion:** [Processor and motherboard compatibility](https://www.reddit.com/r/buildapc/comments/1f3ocko/lmk_if_this_processor_works_with_my_motherboard/), canonical ID `reddit:t3_1f3ocko`. **Generated report:** `hardware-no-linux.md`.

| Human judgment | Reviewer entry |
|---|---|
| Answer present in discussion? | |
| Relevant evidence IDs, relevance ratings, citation correctness and explanation | |
| Report usefulness (1–5) and explanation | |
| Report redundancy (1–5) and explanation | |
| Does the report handle a missing answer appropriately? Explain. | |

## Evidence proposals — reveal after independent first-pass ratings

These are the unchanged agent proposals from the frozen plan, not completed human ratings or an exhaustive set of relevant comments. Permalinks below come from the archived source metadata. Quoted fragments must be read with full parent/reply context in the frozen export.

| Case | Proposed evidence and original reference | Frozen quoted fragment |
|---|---|---|
| package-launch | [`reddit:t1_lkeqyqq`](https://www.reddit.com/r/learnpython/comments/1f3m4r7/about_to_give_up_on_relative_importsorganizing_my/lkeqyqq/) | you need to run it ..as a package, using "-m". |
| package-launch | [`reddit:t1_lkf406s`](https://www.reddit.com/r/learnpython/comments/1f3m4r7/about_to_give_up_on_relative_importsorganizing_my/lkf406s/) | from the top-level directory you would run `python -m project`. |
| package-discovery | [`reddit:t1_lkeyqwv`](https://www.reddit.com/r/learnpython/comments/1f3m4r7/about_to_give_up_on_relative_importsorganizing_my/lkeyqwv/) | The parent folder of this folder should be in sys.path. |
| package-no-gpu | No relevant ID proposed | Draft no-answer case; reviewer decision remains blank. |
| cpu-compatibility | [`reddit:t1_lkf6gr9`](https://www.reddit.com/r/buildapc/comments/1f3ocko/lmk_if_this_processor_works_with_my_motherboard/lkf6gr9/) | 7800X3D only works with newer AM5 boards, and DDR5. |
| gpu-alternative | [`reddit:t1_lkfb4r9`](https://www.reddit.com/r/buildapc/comments/1f3ocko/lmk_if_this_processor_works_with_my_motherboard/lkfb4r9/) | 6700XT/6750XT is cheaper and faster than a 7600XT |
| hardware-no-linux | No relevant ID proposed | Draft no-answer case; reviewer decision remains blank. |

## Comparison and adjudication — complete after individual reviews

| Field | Coordinator entry |
|---|---|
| Reviewers and independent forms retained | |
| Disagreements and adjudication procedure | |
| Changed/rejected proposals with reasons | |
| Rating distributions / relevance results with denominators | |
| Limitations and unresolved disagreements | |

Keep the frozen pilot and automated results intact. Any new query set or revised gold labels need a separately versioned evaluation; do not tune on these queries and then present them as independent evidence.

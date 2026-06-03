# ML Workshop Model Evaluation Worksuite Report

## What Was Built

ML Workshop now has a structured model evaluation worksuite around Ronnie's imported base model artifact. The new layer is designed as an intelligence-engineering surface, not a chatbot demo. It separates model artifact readiness, inference configuration, prompt experiments, next-token inspection, cloze tests, sentence probes, probability visualization, and saved evaluation traces.

The system is honest about the current runtime boundary: the checkpoint is present and loadable, but the exact SentencePiece tokenizer artifact is not present locally. Prompt generation, decoded next-token inspection, cloze scoring, and sentence continuation tests are therefore implemented but currently return structured `unavailable` states until the tokenizer is imported.

## Model Control Panel

The frontend now exposes:

- checkpoint path
- checkpoint step
- tokenizer status
- runtime note
- context length
- temperature
- top-k
- top-p
- max new tokens
- seed
- repetition penalty
- deterministic decoding toggle

The backend runtime status endpoint is:

```text
GET /api/model-eval/status
```

Current verified status:

- checkpoint exists: `true`
- checkpoint step: `499999`
- context length: `2048`
- SentencePiece package available: `true`
- tokenizer artifact: `missing`
- runtime status: `blocked`

## Generation Lab

Added a controlled free-generation panel with:

- prompt input
- generation action
- output area
- latency/config metadata
- new-seed control
- save-trace action

Endpoint:

```text
POST /api/model-eval/generate
```

Current behavior:

- returns a structured `unavailable` record while tokenizer is missing
- does not fake text output
- includes runtime readiness metadata explaining the block

## Sentence Test Suite

Added a coherent sentence probe suite using prompts such as:

- `The sun rose over the`
- `In the middle of the night, she`
- `The scientist opened the notebook and`
- `A machine learning model learns by`
- `The city was quiet because`

Endpoint:

```text
POST /api/model-eval/sentence-suite
```

Implemented heuristic scoring for when generation becomes available:

- ends with punctuation
- minimum length
- repeated-token loop detection
- word count

## Cloze / Final Word Completion

Added final-word completion tests focused on next-token behavior:

- `The capital of France is ___`
- `The opposite of hot is ___`
- `A dog says ___`
- `The sky is blue and grass is ___`
- `At night, the moon is in the ___`
- `Two plus two equals ___`

Endpoint:

```text
POST /api/model-eval/cloze
```

When tokenizer-backed inference is available, this route will return top-token predictions, exact/partial match flags, and token/probability metadata.

## Next Token Inspector

Added a next-token inspection panel:

- prompt input
- optional expected token
- top-k control from shared inference config
- token probability table
- entropy/confidence fields
- exact/partial match metadata
- save-trace action

Endpoint:

```text
POST /api/model-eval/next-token
```

Current verified request:

```text
prompt: Paris is the capital of
expected: France
```

Current response status:

```text
unavailable
```

Reason:

```text
Exact SentencePiece tokenizer artifact is missing; prompt generation, cloze tests, and next-token decoding are blocked.
```

## Probability Visualization

The frontend includes reusable probability bars for token prediction records:

- rank
- decoded token
- raw tokenizer piece
- token id
- probability percentage
- horizontal confidence bars

If no real token probabilities are returned, the panel shows a styled empty state instead of a blank plot.

## Eval Result Store

Added a local JSONL result store:

```text
artifacts/eval_runs/model_eval_results.jsonl
```

The path is ignored in `.gitignore`.

Saved records include:

- prompt
- test type
- generated output
- expected answer
- top tokens
- inference config
- timestamp
- latency
- model identifier
- notes
- warnings/errors
- metadata

Endpoints:

```text
GET /api/model-eval/results
POST /api/model-eval/results
```

## Frontend Design

Added:

- `frontend/src/components/ModelEvalWorkbench.tsx`
- evaluation controls and panels in `frontend/src/app/page.tsx`
- responsive workbench styles in `frontend/src/app/globals.css`

The design stays aligned with the existing ML Workshop / Ronnie's Lab cockpit:

- dark scientific shell
- compact metric cards
- technical controls
- token tables
- probability bars
- explicit unavailable/error states
- no chatbot framing

## Backend / Inference APIs

Added:

- `mlworkshop_intel/model_eval.py`
- `scripts/model_eval_cli.py`
- `frontend/src/lib/modelEvalApi.ts`

Added routes:

```text
GET  /api/model-eval/status
POST /api/model-eval/generate
POST /api/model-eval/next-token
POST /api/model-eval/cloze
POST /api/model-eval/sentence-suite
GET  /api/model-eval/results
POST /api/model-eval/results
```

The Python module includes real inference implementation paths for:

- loading the checkpoint
- loading SentencePiece tokenizer
- encoding prompts
- decoding tokens
- next-token probability ranking
- entropy/confidence calculation
- sampling with temperature/top-k/top-p
- repetition penalty
- deterministic argmax decoding

Those paths activate once the exact tokenizer exists.

## Tests Run

```bash
/opt/anaconda3/bin/python -m pytest -q
# 16 passed
```

```bash
npm run lint
# passed
```

```bash
npm run build
# passed
```

## Browser / Runtime Verification

Server:

```text
http://127.0.0.1:3027
```

Server logs confirmed:

```text
GET / 200
GET /api/model-eval/status 200
GET /api/model-eval/results 200
POST /api/model-eval/generate 200
POST /api/model-eval/next-token 200
```

API verification confirmed:

- model status returns checkpoint metadata
- generation returns structured unavailable state
- next-token inspection returns structured unavailable state
- saved result list route returns valid JSON

## Known Limitations

- The exact SentencePiece tokenizer artifact is still missing.
- Prompt generation, cloze scoring, and next-token decoding are blocked until tokenizer import.
- The current inference API is CLI-backed and loads the model per live inference request once tokenizer exists.
- A persistent Python inference server would be better for repeated interactive evaluation after tokenizer recovery.
- No qualitative model quality claims are made yet.
- No benchmark-grade scoring has been implemented yet.

## Recommended Next Push

1. Recover/import the exact SentencePiece `.model` and `.vocab` artifacts.
2. Re-run `/api/model-eval/status` and confirm runtime changes from `blocked` to `ready`.
3. Run first prompt generation and next-token tests.
4. Add a persistent Python model server for cached model loading.
5. Add fixed eval slices:
   - common sentence endings
   - educational QA
   - repo-science language
   - systems/ML language
   - repetition/loop stress tests
6. Add eval report export and comparison across seeds/temperatures.

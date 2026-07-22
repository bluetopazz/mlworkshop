# ML Workshop Frontend Design Revolution Report

## GitHub Design References Reviewed

### `bluetopazz/opuworkshop`

Reviewed:
- repository structure and frontend presence
- README positioning around engineering cockpit workflows
- frontend shell direction and technical workbench posture

Patterns extracted:
- dark engineering control room
- technical panel density without generic dashboard filler
- explicit system-state framing
- strong workbench language around visualization and bounded operations

Applied to ML Workshop:
- new route shell and nav chrome
- stronger control-panel hierarchy on `/hpc`
- more explicit workbench framing on `/transformer` and `/physics-ai`
- improved artifact-backed visualization framing

### `bluetopazz/quant`

Reviewed:
- README and platform/operator framing
- notebook-to-platform transition language
- dense research observatory posture

Patterns extracted:
- observatory-style metric strips
- operator-facing information density
- clearer research memory and provenance posture

Applied to ML Workshop:
- top-level metric/status strips across routes
- denser mission-control and ledger summaries
- stronger memory/provenance framing on `/ledger`

### `bluetopazz/Quant-Market-Analysis`

Reviewed:
- secondary macro research repo positioning

Patterns extracted:
- structured research memory and analysis-first tone

Applied to ML Workshop:
- route-level descriptive hierarchy and less generic dashboard labeling

## Shared Design System

Implemented:
- `AppShell` route-transition wrapper in [frontend/src/components/AppShell.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/AppShell.tsx)
- shared primitives in [frontend/src/components/WorkbenchPrimitives.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/WorkbenchPrimitives.tsx)
- redesigned Ronnie’s Lab-native route nav in [frontend/src/components/RouteNav.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/RouteNav.tsx)
- updated shared header path in [frontend/src/components/SuitePanels.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SuitePanels.tsx)
- expanded semantic shell/motion/layout styling in [frontend/src/app/globals.css](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/globals.css)

New shared primitives:
- `PageHeader`
- `SectionHeader`
- `StatusBadge`
- `Panel`
- `PanelBody`
- `MetricCard`
- `ActionButton`
- `TraceCard`
- `EmptyState`
- `LoadingState`
- `ErrorState`
- `CodeBlock`
- `PathLabel`
- `ComparisonPanel`
- `VisualizationFrame`

Design-system effects:
- consistent graphite/ink shell
- amber/orange signal accents
- tighter header rhythm
- stronger badge language
- reusable action-button states
- route-level status strips
- explicit route transitions

## Route-by-Route Changes

### `/`

Changed:
- replaced the old hero with a Mission Control page header
- added a high-signal runtime/status strip
- converted quick actions into design-system buttons
- split the landing area into mission and instrument panels

### `/transformer`

Changed:
- added route-level header and status strip
- upgraded internal tab navigation with animated active state
- added stronger banner hierarchy inside the room
- improved generation output with copy action, latency/token badges, and clearer streaming presentation
- added a compact next-token metric hero ahead of probability bars

### `/hpc`

Changed:
- added route-level header and status strip
- improved Slurm launcher with explicit template meta badges
- upgraded render/submit/status/log buttons to consistent action controls
- converted script and log output into design-system code blocks

### `/physics-ai`

Changed:
- added route-level header and summary strip
- upgraded room tabs with animated active indicator
- converted quick actions and launcher controls to the shared button system
- improved comparison badges and visualization badges to use the shared status language
- preserved honest missing-artifact behavior

### `/ledger`

Changed:
- added route-level header and status strip
- strengthened provenance framing at the route level before the existing ledger workbench loads

## Motion System

Implemented:
- route transitions through `AppShell`
- animated active nav indicator
- animated transformer room tab indicator
- animated physics room tab indicator
- panel/status hover lift preserved and normalized
- button hover/press feedback normalized
- live status pulse via shared badge

Constraints preserved:
- no bounce-heavy motion
- no fake visual drama
- no changes to backend semantics

## Microinteractions

Added or improved:
- nav active-state glow
- action-button hover, press, busy, and disabled states
- transformer room tab transitions
- physics room tab transitions
- generation copy action
- stronger generation metadata badges
- stronger Slurm launcher feedback states

## Container/Text Safety

Hardened:
- explicit route-level metric grids
- reusable code block styling for long scripts/logs
- stronger nav/link overflow handling
- route headers and panels built around `min-width: 0`
- long technical strings continue using truncation/title exposure where already present

## Browser QA

Runtime used:
- built app served locally on `http://127.0.0.1:3100`
- Node runtime from `torch-gpu` env because system Node 18 is too old for Next 16

Verified routes:
- `/`
- `/transformer`
- `/hpc`
- `/physics-ai`
- `/ledger`

Verified APIs:
- `/api/model-eval/status`
- `/api/model-eval/results`
- `/api/slurm`
- `/api/physics-ai/status`
- `/api/physics-ai/comparisons`
- `/api/ledger`

Verified interactions by live API call:
- generation
- next-token
- cloze
- sentence-suite
- Slurm render preview
- Physics-AI launch preview

Limitation:
- this environment did not provide an interactive browser automation surface, so QA was performed by serving the built app locally and inspecting live route/API output rather than visually clicking through a browser session.

## Tests Run

- frontend lint via local ESLint binary
- frontend production build via Next 16 using Node `v24.13.0` from `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/node`
- live route/API verification against the served build on port `3100`

Not run:
- `pytest -q`

Reason:
- this pass was frontend/design focused and did not change backend runtime logic or Python interfaces

## Remaining Design Debt

- `ModelEvalWorkbench`, `LedgerWorkbench`, and some `SuitePanels` sub-surfaces still rely on legacy CSS class structure underneath the new shell
- `/ledger` would benefit from a fuller card/timeline redesign instead of route-level framing only
- `/physics-ai` still needs a future pass for richer artifact-backed direct-comparison panels once more runs become `comparison_ready`
- a real browser-driven visual QA sweep is still worth doing when Playwright or an equivalent browser harness is available in the environment

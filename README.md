# cad2go

**Team E · Sphere Forge #1 (Prompt to CAD)**

cad2go turns a mechanical design brief and 8 rendered views into a single valid CAD solid (`.stp`). A vision LLM writes CadQuery code. Each attempt runs in a sandbox and is scored against the part's own measurements and silhouettes, and the model gets the score plus an overlay image to repair from. A cheap geometric fallback runs alongside, so every part always gets a usable solid.

## How it works

```
                ┌── 1. fallback box (bbox from facts.json)        → written immediately
inputs/case ────┼── 2. lazy coder: visual hull, no AI (seconds)   → overwrites the box
                └── 3. LLM coder: 4 parallel repair chains        → replaces 2 only if it scores higher
```

1. **Safety net.** Before anything else, every case gets a box the size of its `facts.json` bounding box. A missing file scores 0, so nothing is ever left missing.
2. **Lazy coder** (`lazy_coder.py`). Builds a visual hull: the top, front and right silhouettes are scaled to the bounding box, extruded through the part and intersected. Iso views carve away more, and holes listed unambiguously in `facts.json` are cut. The result is checked to survive a STEP round trip.
3. **LLM coder** (`llm_coder.py`). Runs in a background thread while the lazy coder works. For each case it runs several independent chains in parallel:
   - **scratch** chains build the part from nothing;
   - **hull** chains start from the lazy coder's hull and must *edit* it (cut missing cavities and bores) whenever the hull already scores well;
   - repeated chains are told to pick a different construction strategy (revolve vs. extrude vs. booleans), so they explore instead of duplicating.

   Each turn the model gets the brief, `facts.json`, the 8 views and its last result's feedback. It returns a short plan and a full CadQuery script.
4. **Sandbox and scoring** (`cad_runner.py`). Generated code runs in a subprocess with a timeout, since OpenCASCADE isn't thread-safe and generated code can hang. The result is reduced to one valid solid and exported. It is then scored by our own strict proxy evaluator. Feedback is a text breakdown plus a 6-view silhouette overlay: grey where both match, red for missing material, blue for extra material, with mm grid lines.
5. **Pick the winner.** Per case, the best LLM build replaces the lazy result only if it scores higher on the same proxy.

### Proxy evaluator

We can't see the official scorer, so `eval_tool.py` and `run_checks.py` estimate it from `facts.json` and the views alone (no answer files). They give 15+ proxies in four families: volume, surface/contour, dimensions, and holes/genus. Each family contributes its *worst* proxy, so a part can't do well by excelling on one metric:

| family | weight | proxies |
| --- | --- | --- |
| volume | 0.30 | volume ratio, inside-hull fraction, axis silhouette IoU, IoU estimate |
| surface | 0.30 | area ratio, contour match (normal + strict), feature positions, iso silhouette IoU (handedness) |
| dimensions | 0.20 | bbox per axis, sorted bbox, feature dimensions |
| holes | 0.20 | exact genus, hole groups, silhouette holes |

### Making the LLM loop behave

- **Anti-gaming.** Volume and surface area are checks, not targets. A script that contains the target totals, or tunes a parameter until they match, is rejected without running. Matching the totals with misplaced material scores worse on 3D overlap.
- **Restart from best.** If an attempt is worse than the best so far, it is thrown away and the conversation resets to the best state. Two failed runs in a row do the same.
- **Early stopping.** A chain stops at a score of ≥ 0.97, after a plateau, or when another chain has already solved the case.
- **Escalation.** Every call uses the base model. A chain that is stuck below 0.9 gets one call to a stronger model.
- **Genus rule.** The prompt and the feedback both stress the exact through-hole count, since it is pass/fail.
- **Skills library** (`skills.py`). Helpers preloaded into every generated script: `cyl`, `safe_union`, `safe_cut`, `safe_fillet`, `safe_chamfer`, `polar_array`, `revolve_profile`, `facts_holes` (genus-guarded) and `facts_bosses`. Any boolean or fillet that would break the solid is skipped and reported instead of crashing the run.
- **Context control.** Only the latest overlay image is kept in the conversation, and images are downscaled to 768 px.

## Repo layout

```
scripts/
  main.py          entrypoint: fallback → lazy coder → LLM coder → pick best
  lazy_coder.py    visual-hull solid from silhouettes + facts.json holes, no AI
  llm_coder.py     LLM generate / execute / score / repair loop, parallel chains
  cad_runner.py    sandboxed worker: exec | score | hull; builds feedback + overlay
  eval_tool.py     strict proxy evaluator (volume, surface, dimensions, holes)
  run_checks.py    score a folder of .stp files; harshest-per-family combination
  facts_tools.py   parse facts.json, measure a part, place listed holes/bosses
  skills.py        helper functions injected into generated CadQuery scripts
tests/             submission-format checks (inputs complete, outputs are valid solids)
artifacts/
  inputs/          practice set (9 parts)
  outputs/         our generated test_case_<n>.stp (committed, submitted by CI)
.ci/push.sh        build + push image, upload outputs
Dockerfile         the frozen agent: dependencies + model settings
```

## Running

```sh
uv sync
python scripts/main.py --input_dir artifacts/inputs --output_dir artifacts/outputs
```

Score a set of outputs with our proxy:

```sh
cd scripts && python run_checks.py ../artifacts/inputs ../artifacts/outputs   # also writes scores.csv
```

Run only the LLM coder on chosen cases:

```sh
cd scripts && python llm_coder.py ../artifacts/inputs /tmp/out test_case_6 test_case_9
```

### Configuration

The LLM endpoint is any OpenAI-compatible vision API, read from `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `OPENAI_MODEL`. Our submission uses Claude through Anthropic's OpenAI-compatible endpoint. The settings are frozen in the Dockerfile, and the API key is supplied at run time, never baked into the image.

| variable | value in image | meaning |
| --- | --- | --- |
| `OPENAI_BASE_URL` | `https://api.anthropic.com/v1/` | LLM endpoint |
| `OPENAI_MODEL` | `claude-sonnet-5-5` | base model for every call |
| `LLM_ESCALATE_MODEL` | `claude-opus-5-5` | used when a chain is stuck |
| `LLM_ESCALATE_MAX` | `1` | escalations per chain |
| `LLM_CHAINS` | `scratch,hull,scratch,hull` | parallel chains per case |
| `LLM_MAX_ITERS` | `5` | attempts per chain |
| `LLM_MAX_TOKENS` | `32000` | max reply length |

More knobs (`LLM_GOOD_ENOUGH`, `LLM_PATIENCE`, `LLM_EXEC_TIMEOUT_S`, `LLM_IMG_PX`, `LLM_SKILLS`, ...) are documented at the top of `llm_coder.py`. If `OPENAI_MODEL` is unset, the LLM coder is skipped and the lazy coder's output is submitted.

For local development, copy `.env.example` to `.env`. It is ignored by git and Docker.

### Time budget

The full run must finish in 20 minutes. `main.py` budgets 18 minutes, and the LLM coder's deadline is 2.5 minutes before that, which leaves time to compare results and copy the winners. Fallback boxes are written first, so even a run that is killed still leaves valid files.

## Results

Combined score on our internal proxy over the 9 practice parts, as the pipeline grew:

| version | proxy |
| --- | --- |
| lazy coder only | 0.449 |
| + LLM CadQuery coder with repair loop | 0.730 |
| + best-of-2 chains (scratch + hull), Opus escalation | 0.888 |
| + skills library, restart-from-best, anti-gaming (honest scoring) | 0.857 |
| final: Sonnet + Opus, 4 chains | test_case_6 went from 0.43 to 0.88 |

The dip from 0.888 to 0.857 is deliberate. It came from rejecting solutions that matched the volume total with misplaced material.

## Submission

Merging to `main` triggers CI (`.github/workflows/ci.yaml`): tests, an image build, a push to the organisers' registry, and an upload of `artifacts/outputs/`. PRs only run tests and the build. The organiser credentials are stored as GitHub Actions variables and secrets, not in the repo.

To check the image the way it is judged (non-root, read-only inputs):

```sh
docker build --platform linux/amd64 -t cad2go .
mkdir -p out && docker run --rm --user "$(id -u):$(id -g)" --env-file team-e.env \
    -v "$PWD/artifacts/inputs:/data/inputs:ro" -v "$PWD/out:/data/outputs" \
    cad2go python scripts/main.py --input_dir /data/inputs --output_dir /data/outputs
```

# Website Delight Plan — BlitzID

Status: proposal. Scope: `web/` (Jinja templates + `app.css` + `app.js`), no API changes.
Constraint from the team: keep the site clean, clear, and keep the current colors
(navy + yellow, monospace-forward). We are adding a delight layer, not a redesign.

## What the research says (Tavily, 2026-12)

1. **Treat the first viewport as a poster, not a document.** Hero budget: brand,
   one headline, one supporting sentence, one CTA group, one dominant visual.
   Sources: OpenAI *Designing delightful frontends with GPT-5.4* and its
   `frontend-skill` (github.com/openai/skills `.curated/frontend-skill`).
2. **Ship 2–3 intentional motions, not ambient animation.** One hero entrance
   sequence, one scroll-linked/depth effect, one hover/reveal transition. Motion
   creates presence and hierarchy, never noise. Same source.
3. **Micro-interaction physics:** never linear easing; hover/feedback 100–200 ms,
   state/page transitions 300–450 ms, one consistent motion language across the
   site (aditjangid.com, capiproduct.com, The HypeEdge).
4. **Scroll-driven CSS animations are ready (2026)** — `animation-timeline: scroll()/view()`
   at ~88% coverage — but must be enhancement-only: gate with
   `@supports (animation-timeline: view())` and `@media (prefers-reduced-motion: no-preference)`,
   never load-bearing for content (dev.to/raxxostudios, uiarchives.com, cssawwards.com).
5. **AI agents produce generic UI unless the design system is encoded as a skill.**
   Codify brand tokens, hard rules, and litmus checks into a repo skill; verify
   every visual change with a Playwright screenshot-critique loop (the
   `webapp-testing` skill pattern; OpenAI notes Playwright inspection materially
   improves polish). Mood-board/reference-first beats prompting from scratch.
6. **AI slop is an averaged style and is now named-and-shamed** — gradient-text
   headlines, card grids, label/pill soup, stock visuals, "delve/seamless/elevate"
   copy. The counter-move is intentionality: a design system defined up front,
   distinctive typography, hierarchy through weight and color, fewer consistent
   choices (925studios.co, `anti-slop-design` skill, ShipThemes). See the
   anti-slop guardrails below.

## Current state (from 2026-12-06 screenshots + code read)

- Landing (`landing.html`, 480 lines) already follows the poster narrative:
  hero → what-you-get → three calls → data handling → plans → FAQ → CTA. Good bones.
- Zero delight: `app.js` is 79 lines; hero ID card + response panel are static
  images; no entrance motion, no scroll reveals, no hover play, no memorable moment.
- `key_created.html` (one-time key reveal) is the one natural peak moment and is
  plain today.
- Privacy/Terms are placeholder copy ("This page is being finalized") — content gap.
- Surface is small: `app.css` 2,179 lines, `app.js` 79 lines → all work is local
  and low-risk.

## Design principles for this repo

- Preserve: mono type, navy/yellow palette, copy clarity, docs calm.
- Delight budget: 2–3 intentional motions per page (entrance, scroll, hover).
- All motion transform/opacity-only; all of it optional (reduced-motion +
  `@supports` gates); static fallback must look complete.
- One memorable moment per page, product-true: we sell "the machine reads the ID" —
  the delight should be watching that happen.

## Anti-slop guardrails (Tavily, 2026-12)

Delight and slop fail in opposite directions but look similar in a diff. These
rules keep the pass on the right side (sources: 925studios.co AI-slop guide,
wpbeaverbuilder.com, the `anti-slop-design` skill (Ferousco-dev / Anthropic
Skills Marketplace), whattheweb.co.in, explainx.ai, is-this-ai-slop).

**Visual tells to reject:**
- Gradient-text headlines, italic+gradient word mixes, purple/blue gradient
  backgrounds, glassmorphism cards "because they look premium".
- Generic card grids as section filler; rounded media cards and floating badges
  (already rejected by the frontend-skill hard rules).
- Decorative text devices sprinkled everywhere: eyebrow labels, mono captions,
  and pills above every heading. Our mono eyebrow system is brand — keep it a
  closed system (current count/rhythm), do not add new label styles in this pass.
- Stock/placeholder visuals; abstract gradient blobs as the "hero image".
- Parallax/gradient/animation *layers* — over-designing is its own slop. Fewer,
  consistent choices (Linear/Notion/Stripe pattern) beat stacked effects.

**Copy tells to lint out of every new string:**
- Words: delve, tapestry, realm, landscape, leverage, utilize, seamless, robust,
  vibrant, crucial, pivotal, multifaceted, elevate, unlock, empower, journey,
  game-changer, testament.
- Phrases: "in today's fast-paced world", "it's worth noting", "a testament to",
  "harness the power", "unlock the potential", "not just X, it's Y".
- Structures: em-dash spam, automatic lists of three, "It's not just X — it's Y".
- Our voice is already right ("We read the ID. You keep the rules."): short,
  declarative, product-true. New copy must read like it, not like a launch post.

**Enforcement:** a copy lint (banned-word grep) and the slop-tells checklist run
inside the `delight-review` command (W5) before any visual change lands.

## Workstreams

### W1 — Hero moment: the live scan (the memorable one)

The hero already shows an ID specimen + JSON response panel. Make the product
demo itself the delight:

- A scan line sweeps the ID card; as it passes each field, the matching JSON key
  in the response panel types in and its chip highlights — ID↔JSON in sync.
  This is the value prop made visible, not decoration.
- Pointer-move tilt/parallax on the ID card (2–4° max, spring return).
- Load entrance: brand → headline → CTA stagger (three 240–400 ms steps), then
  the scan starts.
- Idle loop: when the scan finishes, hold, then subtle re-scan or field pulse —
  never busy at rest.
- Files: `landing.html` hero block, `app.js` (module for the demo), `app.css`
  (demo styles + keyframes). Keep the demo JS < 8 KB and CSS-driven where possible.

### W2 — Motion system in `app.css`

- Tokens: `--ease-out-expo`, `--ease-spring`, duration scale `--t-fast: 140ms`,
  `--t-med: 320ms`, `--t-slow: 480ms`; use everywhere (rule: consistent language).
- Scroll reveals: sections fade+rise 12–16 px on `animation-timeline: view()`,
  gated behind `@supports` + `prefers-reduced-motion: no-preference`; static
  fallback is the current page.
- Micro-interactions: CTA buttons (lift + yellow glow 140 ms), nav links (underline
  slide), FAQ rows (chevron rotate + content height reveal), plan cards (border
  glow on hover), inline code/JSON blocks (copy-on-click with "copied ✓" morph).
- Optional (P2): cross-document `@view-transition` for marketing→docs nav.

### W3 — Product-surface micro-delight

- `key_created.html`: typewriter/mask reveal of the one-time key + copy-to-clipboard
  with a morphing confirm; the page should feel like an unboxing (it is the user's
  first "win").
- `dashboard.html`: usage bars grow to value on load (staggered), quota ring/percent
  counts up, key rows reveal; empty state gets a friendly precise line
  ("No keys yet — mint your first above.").
- `error.html` 404 and the login no-provider state: one line of personality,
  consistent with the product voice.

### W4 — Atmosphere (keep the colors)

- Hero background: subtle depth on the existing navy — radial glow behind the ID
  card in the brand yellow at low opacity, faint grid/noise texture (inline SVG,
  ~1 KB). Rule from research: flat single-color backgrounds read generic.
- Section rhythm: mono "stamp"-style eyebrow labels (already used) + one passport-
  stamp micro-graphic as a divider motif, used twice max — restraint.
- Do not touch docs/dashboard visual language beyond W3 (those surfaces must stay
  calm and dense).

### W5 — Agent skills so this sticks (the "skills" ask)

- `.kilo/command/delight-review.md`: a review command that runs the screenshot loop
  we used today (headless Chrome CDP at 1440 px + 390 px, full-page), checks the
  litmus questions below, and runs the anti-slop checklist + copy lint above
  before any visual change lands.
- `web/DESIGN-SYSTEM.md`: brand tokens (colors, type roles, spacing, easing,
  motion budget) written for agents and humans; every future prompt/PR references
  it instead of "make it pop". Adapt the OpenAI `frontend-skill` hard rules
  (brand-first, no card grids, one idea per section, 2 typefaces, one accent)
  and the `anti-slop-design` skill philosophy (typography as brand, hierarchy
  through weight/color not size, interaction density = "speed is the aesthetic");
  do not vendor either wholesale (license check first).
- Working loop per change: mood board or before-screenshot → implement → screenshot
  → critique against litmus checks → refine. Never ship a visual change without
  the after-screenshot.

## Phasing

| Phase | Content | Effort |
|---|---|---|
| P0 | W2 motion tokens + micro-interactions + scroll reveals + W3 key_created moment + reduced-motion gates | ~½ day |
| P1 | W1 live-scan hero (entrance, scan↔JSON sync, tilt) + W4 hero atmosphere | 1–2 days |
| P2 | W3 dashboard/error/login polish, W4 stamp motif, view transitions, W5 skills | ~1 day |

## Acceptance criteria

- Litmus (from the frontend-skill): brand unmistakable without the nav; one strong
  visual anchor; page understood by scanning headlines; each section one job;
  motion improves hierarchy (recordable in a quick video); still premium with all
  decorative shadows removed.
- Performance: landing LCP ≤ 2.5 s, CLS = 0, INP ≤ 200 ms on a mid-tier laptop;
  motion uses transform/opacity only; hero demo JS < 8 KB.
- Accessibility: every animated behavior gated on `prefers-reduced-motion` +
  feature `@supports`; keyboard-reachable interactive elements; contrast unchanged.
- Anti-slop: zero hits from the copy lint (banned words/phrases) in new strings;
  no gradient-text headlines, no new decorative label styles, no effect added
  without a hierarchy or affordance reason; a reader of the diff can name what
  each motion is *for*.
- Verification: before/after Playwright screenshots at 1440×2400 and 390×844 for
  `/`, `/dashboard` (empty + populated), `key_created`; visual critique pass done.

## Risks

- Dev audience distrusts showy sites → mitigation: motion budget and product-true
  moments only (the scan, the key reveal), never ambient noise.
- The delight pass itself drifting into slop → mitigation: the anti-slop
  guardrails and copy lint are acceptance gates, not suggestions; every added
  effect must name its hierarchy/affordance reason in the diff.
- Scroll-driven support gaps → mitigation: enhancement-only, static fallback
  complete (pattern from research).
- Demo JS cost on the hero → mitigation: CSS-first, JS only for field sync/tilt,
  measured with Lighthouse after P1.

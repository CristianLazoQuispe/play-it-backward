# Project page: Play It Backward

Static project page for *Play It Backward: Do Sign Language Recognizers Read the Direction of Time?*
(under review), served by GitHub Pages at <https://cristianlazoquispe.github.io/play-it-backward/>.
Plain HTML/CSS/vanilla JS: no build step, no framework. External resources: Google Fonts and KaTeX 0.16.9
from cdnjs (pinned, with SRI). Every asset path is relative, so the page works from any sub-path. The layout
follows the usual academic project page (Nerfies style): light theme only, one centred column.

The page is not meant to be indexed before the review decision: `index.html` carries
`<meta name="robots" content="noindex, nofollow">` and `robots.txt` disallows every path.

## Preview

```bash
cd website
python -m http.server 8000
# open http://localhost:8000
```

## Layout

| Path | What it is |
|---|---|
| `index.html` | the page: header and links, teaser, TL;DR and abstract, reversal test, ASL-Citizen-Rev38, training objectives (Eq. 1), results (Table 3, generated from `tables/tab_02_reversal_test.tex`), per-pair results (precomputed), demo (a link to the Hugging Face Space; the page runs no model), resources, BibTeX, acknowledgements |
| `static/css/style.css` | the page style |
| `static/js/teaser.js` | the animated teaser: a hand-designed synthetic skeleton signs PROMOTE forward and backward, drawn in a pastel version of the usual pose colour coding |
| `static/js/main.js` | KaTeX rendering, the Rev38 pair list, the per-pair results viewer, the scroll-triggered animations of the vector figures, BibTeX copy |
| `static/js/data.js` | the 38 pairs (gloss names from `configs/asl/pairs_certified.csv`) and, for the 19 exact pairs, PocketSign's per-pair mate rates (a readout of the Table 3 runs, not printed in the paper; they sum to the Table 3 mate column) |
| `static/figures/*.svg` | paper figures converted with `pdftocairo -svg` (only figures without ASL-Citizen frames); `fig_04_pairs_dumbbell.svg` is an additional analysis and is labelled as not in the paper. The method figures (paper Figures 2, 3 and 4) are redrawn as inline SVG in `index.html`, between `BEGIN generated` / `END generated` comments, with the same content; they animate once when scrolled into view and are static under `prefers-reduced-motion` or without JavaScript |
| `static/images/` | `og.png` (1200x630 social card), `teaser.svg` (static frame of the skeleton), favicons |
| `static/teaser.gif` | the teaser animation recorded frame by frame (for the repository README) |
| `robots.txt`, `.nojekyll` | no indexing; serve the folder as-is on GitHub Pages |

## Licence constraints

No ASL-Citizen video, frame or pose appears on the page. The teaser motion and the frame strips are
synthetic, and the two paper figures that contain ASL-Citizen video frames (`fig_01_strips`,
`fig_A6_model_examples`) are deliberately not included.

## Release day

1. In `index.html`, set `data-release="public"` on `<html>`: this hides every `.prerelease-only` element
   (the "private until release" notices).
2. Replace "Under review" with the venue (header, `og:description`, `twitter:description`, `og.png`).
3. Add the camera-ready PDF as `static/paper.pdf` and turn the Paper button into a link
   (see the `TODO(camera-ready)` comment); same for arXiv.
4. Complete the BibTeX (`pages`, `doi`) where the `TODO(camera-ready)` comment says.
5. If the page should be indexed, remove the robots meta and `robots.txt`.

## Regenerating the generated assets

`og.png`, `teaser.svg` and `teaser.gif` are rendered with headless Chrome (puppeteer):
`window.PIBTeaser.renderAt(ms)` draws the teaser at any time of its 10-second cycle, so frames can be
captured deterministically (25 fps, device scale factor 2, so the GIF is 1520 px wide and shown at
760 px: sharp on high-density screens) and assembled with `ffmpeg` (palettegen with 256 colours +
paletteuse with Bayer dithering).

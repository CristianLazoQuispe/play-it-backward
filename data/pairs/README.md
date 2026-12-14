# ASL-Citizen-Rev38: source sheets

The reversal-pair annotation layer of the paper. The instrument the code reads is
`configs/asl/pairs_certified.csv` (38 pairs: 19 Exact, 19 Almost Exact) and
`configs/asl/pairs_dropped.csv` (12 candidates not confirmed, with reasons);
`scripts/data/build_pairs_final.py --write` rebuilds both, byte for byte, from the three files here.

| file | what |
|---|---|
| `annotators_sheet.csv` | the 50 candidate pairs, graded in consensus by two annotators |
| `reviewer_sheet.csv` | the 38 pairs kept after the review, pair by pair, by a Deaf native ASL signer, one of the authors (L.U.), who took no part in developing the models; final grade in the last column (8 grades changed) |
| `reviewer_drop_reasons.csv` | the reviewer's reason for each of the 12 candidates not confirmed |

Candidates were proposed from the answers of a reverse-negative model on reversed test clips (the
glosses the reversed clips were most often answered as, agreed across three seeds), so the list is a
lower bound, not a census of the lexicon.

Two glosses are temporally symmetric (`Simetria en el tiempo` = `Simetrico`): KICK1 and ERUPT1. The
paper's primary scoring rule (A) scores their pairs one-sided, CANNOT→KICK1 and MISSING→ERUPT1, and skips
the reversed clips of KICK1 and ERUPT1; `scripts/eval/eval_visual_pairs.py --symmetric` reads them from
the `sym_a` / `sym_b` columns of `configs/asl/pairs_certified.csv`.

**Column glossary.** The two sheets keep the headers of the original annotation workbook, which are
in Spanish: `par` = pair / gloss, `Simetria en el tiempo` = whether the gloss's video is itself
symmetric under reversal (`No`, `Casi` = almost, `Simetrico` = symmetric), `acuerdo A→B` / `acuerdo B→A`
= agreement of the three generator seeds that A reversed reads as B (k/3; **not** an
inter-annotator agreement), `Tipo de Par` = pair type (`Par Exacto` / `Exact Pair`, `Par Casi Exacto` /
`Almost Exact Pair`, `Consultar` = to be checked by the reviewer), `Feedback Larry` = the reviewer's comment (the column is named after the reviewer, a co-author), `Pair Type after Feedback` = the final
grade. `configs/asl/pairs_certified.csv` is the cleaned, English version of the same information.

## Licence

The annotation layer (the three files here and the two files in `configs/asl/`) is released under
**CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>; see [`../LICENSE`](../LICENSE)). It contains gloss
names only; the clips stay under the ASL-Citizen terms and must be obtained from Microsoft Research.
Please cite the paper (`CITATION.cff`) when you use it.

A reversed clip is a synthetic control, never a rendering of the other sign: the pairs say what a
recognizer should answer when a clip is played backward, not that the reverse is a valid signing.

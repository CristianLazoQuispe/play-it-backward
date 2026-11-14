"""Everything that turns a stored clip into the views the loss compares.

Order matters and is fixed by the protocol (docs/paper/protocol.md § Notation, "The three views"):

    window  = sample_window(P)          # ONE window; the same frame indices for every view
    anchor  = A1(window)
    positive= A2(window)
    negative= reverse_time(positive)    # reversal is LAST, applied to the positive's output

The matched family (M0, M4s, M25, M26) adds a fourth view, `block_shuffle(positive)`, built the
same way; the B and R families use the three above.

Two consequences that the code enforces rather than documents:

  * Preprocessing (this package, everything except `augment`) must commute with reversal:
    F(R(P)) == R(F(P)). Interpolation of missing joints, activity trimming and resampling all
    satisfy it; a causal filter or a forward-only fill would not. `tests/test_commutation.py`
    checks it, and carries the counter-example that motivated the rule.
  * Augmentations (`augment`) need NOT commute, because reversal is applied after them. A temporal
    crop is fine as A2. The same crop used as *preprocessing* would be a bug.
"""

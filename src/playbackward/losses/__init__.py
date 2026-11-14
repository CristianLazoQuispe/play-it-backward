"""The single auxiliary loss term.

    L_total = L_task + lambda * L_rank

L_task is an ordinary cross-entropy on forward views only (both forward views in the B family, the
positive alone in the matched family). The reverse receives no label: not the original one, not an
"opposite" one, and not a `reversed` class. Giving it any of those would assert that the synthetic
reverse of a clip is a valid execution of something, which the project explicitly does not claim
(docs/paper/protocol.md § Claims).
"""

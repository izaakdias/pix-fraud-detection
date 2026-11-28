# 0001 · Agent-based simulator, not a synthetic feature table

**Context.** There is no public Pix fraud data. Synthetic tables where the label is a function of the features
make any model look perfect, and they prove nothing.

**Decision.** Simulate agents (customers, merchants, fraud rings, mules) and their events. The label is the
process ("a ring caused this payment"). Features are computed afterwards from raw events only.

**Consequences.** The model has to find footprints, and legit behavior is deliberately built to leave similar
ones. The simulator still encodes my assumptions, so every result is a claim about *this* world. That is why the
modeling recipe is also checked on real labels (ULB card fraud).

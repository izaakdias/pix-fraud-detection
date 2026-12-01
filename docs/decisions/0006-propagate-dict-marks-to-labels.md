# 0006 · Propagate DICT fraud marks into training labels

**Context.** 10–50% of frauds are never reported through MED, so they sit in the training set labeled legit.
That costs most of the 7-point PR-AUC gap between training on reported labels (0.86) and an oracle (0.93).
A classic positive-unlabeled correction (Elkan-Noto) assumes every fraud has the same chance of being
reported. Here that chance depends on the scam type (50% for QR tampering, 90% for account takeover), and the
correction estimated c = 0.55 when the true rate was 0.73. It did not help.

**Decision.** Before training, an unreported payment is relabeled as fraud when it went to a non-merchant account
that already carries a DICT fraud mark at the cutoff, within a few hours of a reported payment to that same
account. Mules serve several victims in a short window, so one victim's report labels the others. The window
is chosen on validation (3–24 h), never on test.

**Consequences.** PR-AUC 0.86 → 0.90, about half of the gap to the oracle closed, with label precision around 92%.
Every window from 3 h to 24 h beats the baseline in every seed. The relabeling uses only information the bank
has at the cutoff. The risk is a false MED claim against a person, which would taint the payments that person
received. Excluding CNPJ keys and keeping the window short limits that. In production the rule should also
require that the marked account was opened recently or received from several unrelated payers.
See [docs/studies.md](../studies.md#1-learning-from-frauds-that-are-never-reported).

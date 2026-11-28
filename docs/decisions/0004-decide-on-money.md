# 0004 · Decide on money, with step-up as a separate action

**Context.** AUC does not say what to do with a payment. The actions have different costs. Blocking a good customer
costs a support call and churn risk, and step-up costs a little friction. They also work differently per scam: step-up
stops a fraudster on a stolen session, but not a victim of social engineering, who authenticates themselves.

**Decision.** Three actions (approve / step-up / block). Two thresholds are tuned on validation to maximize prevented
loss minus friction, capped at 2 blocked good customers per 1,000. Step-up effectiveness is set per typology.

**Consequences.** The output is R$ prevented and customers bothered, which is what a fraud team argues about.
The cost numbers are assumptions in `decision.py`, and changing them changes the thresholds, not the model.

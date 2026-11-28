# 0005 · Model from one bank's point of view

**Context.** An early version leaned on the recipient's devices and inflows. The paying bank only sees those when the
recipient is its own customer. For other banks it sees what DICT exposes: key and account age, and fraud marks.

**Decision.** The model is built for bank 0 (30% share). Recipient-side behavior is NaN when the recipient is at another
bank. Fraud marks are shared, but device-level claims are only known for our own customers.

**Consequences.** Lower but honest metrics, and the model shows how much DICT data is worth.

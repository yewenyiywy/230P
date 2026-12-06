# Explainability plan

Goal: for any result we report, say (a) whether the text score measured what we think it
measured, (b) how much of it a simple method already had, and (c) why each position was
taken, in numbers a reader can recompute. The structure follows the explainability chapter
of the MillTech FX report (split a forecast into named parts that add up; ask whether a
simple rule does the same job; give reasons per position), with two steps added in front
because here a language model sits between the text and the forecast.

| Step | Question | Method | Status |
|---|---|---|---|
| 0 Clock card | Is this an association or something tradable? | Three returns per call (previous close, after the call starts, after it ends + allowance); slope of each piece on each score; allowance grid 0-120 min | Built: `newsalpha clock-card`. Not yet run on the full data |
| 1 Reliability | Does another model read the same field? | Two or more methods on the same texts; rank correlation, common-variance share, opposite cases. Use the ensemble downstream. Never ask a model for counts or ratios | Built: `newsalpha reliability`. Needs two LLM runs on the 2026 calls |
| 2 Validity | Did the model read the field correctly? | Paired edits: change one economic fact, check that only its field moves. About 150 calls (methods disagree + random controls) labelled blind by two people | To do |
| 3 Increment | At the same entry time, what does text add? | price + SUE + press release versus the same + call fields; same events, same entry, same fills | To do; needs 2026 IBES and a cost decision for calls |
| 3b Drift or model | Is the profit what anyone taking that side would earn? | Per side: return of every allowed row (drift), of the model's rows (picked), the difference with a NW t (selection), the effect of sizes; raw drift by delay, year and sign of the first move | Built: written by `newsalpha ablate`. First reading of the 2026-12-01 run: shorts earn the drift, longs lose |
| 4 Simple rule | How much can SUE + FinBERT reproduce? | Fit the LLM score with a linear rule; report R2, rank correlation, the rule's own net Sharpe; read the cases where they disagree | To do |
| 5 Reasons per trade | Why this position? | quote from the text -> field -> baseline forecast -> forecast with text -> did it cross the trade threshold. Costs and realised return in separate columns | To do |
| Appendix | Which part of the call matters? | Shapley split over parts of the call, question-answer pairs kept whole, in units of the score | Only if time allows |

Rules that follow from the reading behind this plan:

- A text score enters the ladder only with its after-the-call slope (`b_A`) reported.
  Ma et al. (2026, arXiv 2610.21659): moving the label start from call start to call end
  flips the return sign for 9.4% of calls, and an LLM valence score that looked strong on
  the event window had no association after the call started.
- An LLM field is trusted only after two methods have scored it. Boustanifar and Mansouri
  (2026, arXiv 2609.31013): seven providers on the same calls agree at a mean rank
  correlation of 0.52; sentiment is the most stable field (0.85).
- "Explained X bp" always means the difference between two stated forecasts, never a share
  assigned to a sentence.
- The benchmark to beat on calls: Koijen and Levy (2026, BFI WP 2026-100) explain 5% of the
  announcement-day return with the surprise alone and 14.3% with a frontier model reading
  the transcript, but test no strategy, no costs and no drift. That gap is this project.

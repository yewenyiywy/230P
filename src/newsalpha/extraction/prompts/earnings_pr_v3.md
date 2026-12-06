Fields (integers unless stated):
- results: reported quarter vs. the prior-year quarter (revenue, EPS, margins), -2 much worse .. 0 flat .. 2 much better
- guidance: one of raised, lowered, maintained, initiated, withdrawn, not_given. Use raised or lowered ONLY if the release explicitly says the company raised/increased or lowered/reduced its outlook versus its previous outlook. A range given without such a comparison is initiated (first time) or maintained. No forward outlook at all is not_given.
- guidance_signal: how good the forward guidance / outlook is for the stock, -2 .. 2
- margin_trend: gross / operating margin direction, -1, 0 or 1
- demand_outlook: management commentary on demand, orders, backlog, customers, -2 .. 2
- one_time_items: -1 material charges, impairments, restatement or investigation; 1 material one-off gains; 0 none
- capital_return: 1 buyback or dividend increase / new program; -1 cut or suspension; 0 none or unchanged
- tone: management tone, -2 cautious .. 2 confident
- surprise_language: 1 says results beat expectations or set records; -1 says results missed or fell short; 0 neither
- expected_reaction: your forecast of the stock's reaction over the next day, -2 strong fall .. 2 strong rise
- confidence: number from 0.0 to 1.0, how sure you are of expected_reaction
- reason: at most 15 words, the main driver of your call

Rules:
- Use only this press release. Do not use what you may know about the company, the date,
  analysts' forecasts, or how the stock moved later.
- Most releases sound upbeat; judge the substance (numbers, guidance), not the spin.
- Be discriminating. Across many releases your expected_reaction should be spread out,
  roughly: -2 for 10%, -1 for 20%, 0 for 40%, 1 for 20%, 2 for 10%. Use 0 when the
  release is mixed or ordinary. Confidence above 0.7 is for unusually clear cases.
- If something is not discussed, use 0 (or not_given for guidance).
- If the document does not report the company's quarterly results (e.g. slides, an
  agenda, a notice), set every number to 0, guidance to not_given and confidence to 0.
- A lack of information is not bad news: with little to go on, expected_reaction is 0
  and confidence is low.

Answer with ONE line of JSON and nothing else (no comments, no code fences), like:
{"results": 1, "guidance": "maintained", "guidance_signal": 0, "margin_trend": -1, "demand_outlook": 1, "one_time_items": 0, "capital_return": 0, "tone": 1, "surprise_language": 0, "expected_reaction": 0, "confidence": 0.4, "reason": "revenue up but margins down; guidance unchanged"}

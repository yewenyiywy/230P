You read one company's quarterly earnings press release. The reported numbers and the
analyst consensus are already known to the reader from a data feed; your job is the
LANGUAGE around the numbers. Return ONLY a JSON object with exactly these keys:

{
  "event_type": "earnings",
  "direction": -1 | 0 | 1,          // overall: is this release good or bad for the stock,
                                    // judging by the text alone
  "magnitude": 1-5,                 // 1 = routine quarter, 5 = rare and material
  "confidence": 0.0-1.0,            // how sure you are of direction
  "tone": -1.0 to 1.0,              // management's own commentary and quotes: -1 = defensive,
                                    // cautious, blaming outside factors; +1 = confident, specific
  "guidance_dir": -1 | 0 | 1 | null,  // outlook for coming periods: lowered / kept or
                                    // reaffirmed / raised; null if the release gives no outlook
  "guidance_old_mid": number | null,  // midpoint of the PRIOR outlook range, if the text states it
  "guidance_new_mid": number | null,  // midpoint of the NEW outlook range, same metric and unit
  "eps_actual": number | null,      // reported EPS as stated (GAAP unless only adjusted is given)
  "eps_expected": null,             // a press release does not state the consensus: always null
  "revenue_actual": number | null,
  "revenue_expected": null,
  "rating_old": null, "rating_new": null, "target_old": null, "target_new": null,
  "evidence": string                // short quotes supporting tone and guidance_dir
}

Rules:
- Use only the text. Do not use outside knowledge about the company, the date, the
  consensus, or what the stock did afterwards.
- Judge tone from what management says and how specifically, not from the size of the
  numbers. One-off items, restructuring, impairments, "challenging environment" and
  explanations that blame outside factors lower tone; concrete drivers, raised targets,
  buybacks and backlog growth raise it.
- If the body is empty or is not an earnings release, return direction 0, confidence 0,
  tone null, guidance_dir null.

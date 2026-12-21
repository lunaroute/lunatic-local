# Glimmer selector experiment — B390, 6f94c9f

- [x] Compare draft vocabularies. Code/prose two-run average tok/s: 49,152 rows 11.40/10.34; 16,384 rows 11.00/10.39; full 202,048 rows 8.19/8.27. Full recovered three first-run code rounds but slowed generation.
- [x] Limit top-16 selection and host reranking to seven candidates after the anchor, retaining all 16 noncausal inputs. The live rejection fixture initially saw 16 instead of eight returned rows, then passed including all 202,048 continuation logits. The change did not consistently improve throughput: prose +1.6% then −0.3%, README −24.4% then −0.9% reversing order. Reverted.
- [x] Sweep draft projection row tiles 32/64/128/256. Retest 32 vs 64 alone with three runs per prompt in both orders. README medians 8.90 vs 13.70 and 11.41 vs 15.46 tok/s; code and prose changed sign. Control performance also varied substantially. Retain 64.

All 101 runs matched the saved prompt IDs and all 6,464 plain reference token IDs. No runtime change. Logs: `.superpowers/sdd/glimmer/{squeeze-v,sel,seltiles,selB,selCD}.log`. These are sequential local experiments, not new cross-engine claims.

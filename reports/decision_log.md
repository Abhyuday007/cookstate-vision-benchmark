# Decision log

| Date/time | Decision | Reason | Impact on scope/time |
|---|---|---|---|
| 2026-11-27 | Download the official public sample but do not redistribute its images; request terms and access for the full dataset | The current USF page provides public Box sample links but no complete license or full archive | Local sample measurements are permitted as a documented evaluation; public image redistribution remains disabled |
| 2026-11-27 | Freeze the S1/S2 construction rules in code before any results exist | Prevent result-aware split selection | Held-out objects are chosen deterministically from object-frequency strata with seed 42 |
| 2026-11-27 | Run a clearly labelled public-sample benchmark while requesting full-data access | Both official Box links expose sample archives; v2 sample contains 141 images and no object labels | Produces measured pipeline/deployment evidence, but cannot support the PRD's S2 or full-data claims |
| 2026-11-27 | Use dynamic INT8 as the deployment fallback | Static INT8 reduced macro-F1 from 0.579 to 0.394; dynamic INT8 retained 95.5% top-1 agreement | Report both outcomes; do not claim lossless static quantization |


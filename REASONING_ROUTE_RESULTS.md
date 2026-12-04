# R5 route by code interface

See the [fixed rule and reproduction commands](REASONING_ROUTE_PLAN.md).
We selected the ORPO T=2 output for function requests and the SFT T=2
output for standard-input requests. The route is a counterfactual selection
of measurements from a rotated, same-machine three-arm run. We did not
claim an independently executed routed server or use any test output to
make routing decisions.

| Variant | Function solved / 6 | Standard-input solved / 6 | All solved / 12 | Solved by 6 s / 12 | Closed thinking / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched SFT T=1 | 1 | 1 | 2 | 2 | 12 |
| SFT T=2 | 1 | 2 | 3 | 2 | 8 |
| ORPO T=2 | 1 | 1 | 2 | 2 | 10 |
| Fixed route, selected from measured traces | 1 | 2 | 3 | 2 | 7 |

The routed policy solved exactly the same tasks as SFT T=2, both by the
token cap and by six seconds. The two T=2 arms solved the same single
function task. The function advantage of ORPO on R4's development screen
did not recur. Timing shared a loaded Mac with other work. The rule adds no
new solves regardless of that timing caveat, so it did not qualify for a
request router or paid follow-up. Vast cost remained USD 0.00. The next local
comparison uses a larger verified SFT mix at both depths.

The cohort and raw runs are at
`.planning/loopedminicpm/skill-depth/interface-route-r5/`. The cohort SHA-256
is `fc3ab1ca903945e415539c6aa69701ac1a8d2e70d4db40d87efe5c8404e5278c`.

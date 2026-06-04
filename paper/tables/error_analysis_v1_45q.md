# Per-question error analysis

Questions with >=1 incorrect configuration: 13 / 45.

| ID | Diagram | Type | Gold | single_shot | graph_only | hybrid | graph (N/E) | hybrid src |
|---|---|---|---|---|---|---|---|---|
| q10 | 4.png | counting | 2 | 2 [OK] | 0 [X] | 2 [OK] | 2/0 | visual_fallback |
| q12 | 4.png | connectivity | Valve.AutoOpen | Valve.AutoOpen [OK] | None [X] | Valve.AutoOpen [OK] | 2/0 | visual_fallback |
| q14 | 5.png | specification | 6 barg | 6 barg [OK] | 00/50 [X] | 6 barg [OK] | 10/2 | visual_fallback |
| q15 | 5.png | connectivity | Unit 3 | TO UNIT 3 [OK] | vessel T001 [X] | TO UNIT 3 [OK] | 10/2 | visual_fallback |
| q16 | 6.png | counting | 8 | 7 [X] | 8 [OK] | 7 [X] | 0/0 | visual_fallback |
| q19 | 7.png | counting | 3 | 3 [OK] | 0 [X] | 3 [OK] | 2/0 | visual_fallback |
| q22 | 8.png | counting | 3 | 3 [OK] | 1 [X] | 3 [OK] | 29/20 | visual_fallback |
| q23 | 8.png | identification | MVC | MVC [OK] | Node 2 [X] | MVC [OK] | 29/20 | visual_fallback |
| q25 | 9.png | counting | 2 | 1 [X] | 2 [OK] | 1 [X] | 4/1 | visual_fallback |
| q27 | 9.png | connectivity | PT | PRESSURE TRANSMITTER [OK] | None [X] | PRESSURE TRANSMITTER [OK] | 4/1 | visual_fallback |
| q28 | 10.png | counting | 2 | 1 [X] | 1 [X] | 1 [X] | 7/3 | visual_fallback |
| q34 | 12.png | counting | 2 | 2 [OK] | 1 [X] | 2 [OK] | 33/18 | visual_fallback |
| q43 | 15.png | counting | 2 | 2 [OK] | 1 [X] | 2 [OK] | 10/1 | visual_fallback |

## single_shot: 3 errors, by inferred source

- visual read error (single full-image pass): 3  (q16, q25, q28)

## graph_only: 11 errors, by inferred source

- graph counting (nodes!=true count or visual recount): 6  (q10, q19, q22, q28, q34, q43)
- graph reasoning / wrong node match: 4  (q14, q15, q23, q27)
- no edges -> connectivity unanswerable from graph: 1  (q12)

## hybrid: 3 errors, by inferred source

- visual read error (single full-image pass): 3  (q16, q25, q28)


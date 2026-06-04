# Per-question error analysis

Questions with >=1 incorrect configuration: 27 / 104.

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
| q58 | 3.png | counting | 4 | 4 [OK] | 0 [X] | 4 [OK] | 6/5 | visual_fallback |
| q59 | 4.png | identification | U | L [X] | L [X] | L [X] | 2/0 | visual_fallback |
| q60 | 4.png | connectivity | Valve.AutoClose | Valve.AutoClose [OK] | None [X] | Valve.AutoClose [OK] | 2/0 | visual_fallback |
| q61 | 4.png | identification | NOT ZERO | NOT ZERO [OK] | Valve.Interlocks [X] | NOT ZERO [OK] | 2/0 | visual_fallback |
| q64 | 5.png | counting | 2 | 2 [OK] | 1 [X] | 2 [OK] | 10/2 | visual_fallback |
| q73 | 8.png | identification | FIC | FIC [OK] | MVC [X] | FIC [OK] | 29/20 | visual_fallback |
| q74 | 8.png | counting | 3 | 3 [OK] | 4 [X] | 3 [OK] | 29/20 | visual_fallback |
| q76 | 8.png | connectivity | MOV | MOV [OK] | The master valve contr [X] | MOV [OK] | 29/20 | visual_fallback |
| q79 | 9.png | connectivity | Globe valve | unregulated air supply [X] | pressure indicator [X] | unregulated air supply [X] | 4/1 | visual_fallback |
| q86 | 11.png | identification | 74LS08D | 74LS08D [OK] | 74LS107D [X] | 74LS08D [OK] | 0/0 | visual_fallback |
| q88 | 12.png | identification | Alcohol storage | ALCOHOL STORAGE [OK] | P-1 [X] | ALCOHOL STORAGE [OK] | 33/18 | visual_fallback |
| q90 | 12.png | counting | 3 | 2 [X] | 1 [X] | 2 [X] | 33/18 | visual_fallback |
| q100 | 14.png | counting | 4 | 3 [X] | 4 [OK] | 3 [X] | 0/0 | visual_fallback |
| q102 | 15.png | identification | FIC | FIC [OK] | FCV [X] | FIC [OK] | 10/1 | visual_fallback |

## single_shot: 7 errors, by inferred source

- visual read error (single full-image pass): 7  (q16, q25, q28, q59, q79, q90, q100)

## graph_only: 24 errors, by inferred source

- graph reasoning / wrong node match: 11  (q14, q15, q23, q27, q59, q61, q73, q76, q79, q88, q102)
- graph counting (nodes!=true count or visual recount): 10  (q10, q19, q22, q28, q34, q43, q58, q64, q74, q90)
- no edges -> connectivity unanswerable from graph: 2  (q12, q60)
- empty-graph -> forced full-image read: 1  (q86)

## hybrid: 7 errors, by inferred source

- visual read error (single full-image pass): 7  (q16, q25, q28, q59, q79, q90, q100)


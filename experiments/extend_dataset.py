"""Extend data/questions.json with additional, image-verified questions.

Every gold answer below was authored by directly viewing the corresponding diagram
in data/diagrams/. Questions reuse the existing schema
{id, diagram, question, answer, type, difficulty} and continue the id sequence (q46+).
The script is idempotent (it skips ids already present) and writes a one-time backup
of the previous file to data/questions_v1.json.

    conda run -n SS python experiments/extend_dataset.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QPATH = ROOT / "data" / "questions.json"
BACKUP = ROOT / "data" / "questions_v1.json"


def q(id_, diagram, question, answer, type_, difficulty):
    return {"id": id_, "diagram": diagram, "question": question, "answer": answer,
            "type": type_, "difficulty": difficulty}


NEW_QUESTIONS = [
    # 1.png -- water treatment block-flow diagram
    q("q46", "1.png", "What unit process directly follows the oxidizing filter?", "IX filter", "connectivity", "easy"),
    q("q47", "1.png", "What regeneration chemical is added to the IX filter?", "KCl", "identification", "easy"),
    q("q48", "1.png", "What tank branches off to the left near the pressure tank?", "Septic tank", "identification", "medium"),
    q("q49", "1.png", "What process stage comes immediately after disinfection?", "Distribution system", "connectivity", "medium"),
    # 2.png -- anion exchange water treatment
    q("q50", "2.png", "How many centrifugal pumps are labeled?", "2", "counting", "easy"),
    q("q51", "2.png", "What is the inlet stream labeled at the left?", "Influent", "identification", "easy"),
    q("q52", "2.png", "What tank is shown at the lower left?", "Backwash tank", "identification", "easy"),
    q("q53", "2.png", "How many 'Filter to Waste' outlets are labeled at the bottom?", "2", "counting", "medium"),
    q("q54", "2.png", "Is the treated water outlet label missing on the right side?", "no", "anomaly", "easy"),
    # 3.png -- SCADA remote stations
    q("q55", "3.png", "What controller label is inside the right remote station?", "RTU", "identification", "easy"),
    q("q56", "3.png", "How many field sensors are shown in the left remote station?", "3", "counting", "easy"),
    q("q57", "3.png", "What end-user device is shown in the Remote Access block?", "Computer", "identification", "easy"),
    q("q58", "3.png", "How many modems are shown in the diagram?", "4", "counting", "hard"),
    # 4.png -- ladder logic
    q("q59", "4.png", "What latch-type coil letter is on the close-control rung?", "U", "identification", "easy"),
    q("q60", "4.png", "Which contact is in parallel with Valve.HmiClose?", "Valve.AutoClose", "connectivity", "medium"),
    q("q61", "4.png", "What state of Valve.Interlocks appears on the lower branch of the close rung?", "NOT ZERO", "identification", "medium"),
    # 5.png -- solvent tank P&ID
    q("q62", "5.png", "What is the tag of the main vessel/tank?", "T001", "identification", "easy"),
    q("q63", "5.png", "What is the pump tag on the discharge line?", "P001", "identification", "easy"),
    q("q64", "5.png", "How many level indicators (L) are shown on the tank?", "2", "counting", "easy"),
    q("q65", "5.png", "According to the legend, what does the letter M stand for?", "Motor or Manway", "identification", "medium"),
    # 6.png -- cryogenic air separation
    q("q66", "6.png", "What rotating equipment is shown to the right of the RHX exchanger?", "Turbine", "identification", "medium"),
    q("q67", "6.png", "What storage vessel is labeled at the bottom center?", "LOX storage", "identification", "medium"),
    q("q68", "6.png", "What process is labeled in the lower-left box?", "Vaporization", "identification", "medium"),
    # 7.png -- generic control loop
    q("q69", "7.png", "What is the controlled variable in this loop?", "Flow rate", "identification", "easy"),
    q("q70", "7.png", "What is the manipulated variable in this loop?", "Valve position", "identification", "easy"),
    q("q71", "7.png", "What component does the actuator operate?", "Control valve", "connectivity", "medium"),
    q("q72", "7.png", "Is a temperature sensor shown in this flow control loop?", "no", "anomaly", "medium"),
    # 8.png -- high-level-select valve control
    q("q73", "8.png", "What controller tag is shown inside the 'Typical of 3' box?", "FIC", "identification", "medium"),
    q("q74", "8.png", "How many flow elements (FE) are shown?", "3", "counting", "easy"),
    q("q75", "8.png", "How many ZT valve-position transmitters are shown?", "3", "counting", "easy"),
    q("q76", "8.png", "What valve does the master valve controller (MVC) operate?", "MOV", "connectivity", "hard"),
    # 9.png -- pressure control loop
    q("q77", "9.png", "What is the inlet stream on the left side?", "Unregulated air supply", "identification", "easy"),
    q("q78", "9.png", "What is the outlet stream on the right side?", "Regulated air supply", "identification", "easy"),
    q("q79", "9.png", "What does the PIC output signal operate?", "Globe valve", "connectivity", "medium"),
    q("q80", "9.png", "Is a flow meter shown in this pressure control loop?", "no", "anomaly", "medium"),
    # 10.png -- dissolved-oxygen control
    q("q81", "10.png", "What instrument tag at the basin is the DO sensor?", "AE", "identification", "easy"),
    q("q82", "10.png", "What instrument tag at the basin is the DO transmitter?", "AT", "identification", "easy"),
    q("q83", "10.png", "What does the AIC controller output operate?", "Control valve", "connectivity", "medium"),
    # 11.png -- digital logic (flip-flops + display)
    q("q84", "11.png", "How many 74LS08D AND gate blocks are shown?", "2", "counting", "easy"),
    q("q85", "11.png", "What is the reference designator of the seven-segment display?", "U1", "identification", "easy"),
    q("q86", "11.png", "What part number is printed on the AND gates?", "74LS08D", "identification", "medium"),
    q("q87", "11.png", "How many seven-segment displays are shown?", "1", "counting", "easy"),
    # 12.png -- gas wellhead / fuel-gas P&ID
    q("q88", "12.png", "What storage vessel feeds the alcohol pump at the upper left?", "Alcohol storage", "identification", "medium"),
    q("q89", "12.png", "What heater is shown on the right side of the diagram?", "Circulating oil heater", "identification", "medium"),
    q("q90", "12.png", "How many PCV pressure control valves are labeled?", "3", "counting", "medium"),
    q("q91", "12.png", "Where does the line at the top left discharge to?", "To flame", "identification", "medium"),
    # 13.png -- distillation process flow
    q("q92", "13.png", "What unit at the top left has fans on top?", "Cooling tower", "identification", "easy"),
    q("q93", "13.png", "What tank stores the feed at the left?", "Feed tank", "identification", "easy"),
    q("q94", "13.png", "What vessel collects the bottoms product at the lower left?", "Bottoms tank", "identification", "medium"),
    q("q95", "13.png", "What unit does the furnace feed?", "Column", "connectivity", "medium"),
    # 14.png -- voice control circuit
    q("q96", "14.png", "How many capacitors labeled C1 through C5 are shown?", "5", "counting", "easy"),
    q("q97", "14.png", "How many resistors labeled R1 through R8 are shown?", "8", "counting", "medium"),
    q("q98", "14.png", "What is the resistance value of R1?", "22K", "specification", "easy"),
    q("q99", "14.png", "What is the resistance value of R5?", "100K", "specification", "medium"),
    q("q100", "14.png", "How many IC gate sections (ICIA to ICID) are shown?", "4", "counting", "medium"),
    # 15.png -- pump with minimum recycle
    q("q101", "15.png", "What rotating equipment is at the center of this diagram?", "Centrifugal pump", "identification", "easy"),
    q("q102", "15.png", "What controller tag receives the flow signal on the recycle line?", "FIC", "identification", "medium"),
    q("q103", "15.png", "What differential pressure gauge is shown across the pump suction?", "PDG", "identification", "medium"),
    q("q104", "15.png", "Where does the minimum recycle line return to?", "Suction vessel", "connectivity", "medium"),
]


def main() -> None:
    existing = json.loads(QPATH.read_text(encoding="utf-8"))
    existing_ids = {row["id"] for row in existing}
    diagrams = {p.name for p in (ROOT / "data" / "diagrams").glob("*.png")}

    # Validation: unique ids, known diagrams, allowed types.
    allowed_types = {"counting", "identification", "connectivity", "specification", "anomaly"}
    seen = set()
    for row in NEW_QUESTIONS:
        assert row["id"] not in seen, f"duplicate new id {row['id']}"
        seen.add(row["id"])
        assert row["diagram"] in diagrams, f"unknown diagram {row['diagram']}"
        assert row["type"] in allowed_types, f"bad type {row['type']}"
        assert str(row["answer"]).strip(), f"empty answer for {row['id']}"

    to_add = [r for r in NEW_QUESTIONS if r["id"] not in existing_ids]
    if not to_add:
        print("No new questions to add (all ids already present).")
        return

    if not BACKUP.exists():
        BACKUP.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"Backed up {len(existing)} questions to {BACKUP.relative_to(ROOT)}")

    merged = existing + to_add
    QPATH.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"Added {len(to_add)} questions; dataset now has {len(merged)} questions.")


if __name__ == "__main__":
    main()

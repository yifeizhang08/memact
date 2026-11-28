# Dataset statistics

Samples tried: 1930

## dev (200 cases)
- **bucket**: memory_conflict=30, no_slot=30, plain_feasible=90, request_override=24, superseded=26
- **gold_label**: conflict_clarify=30, feasible=140, no_slot_abstain=30
- **conflict_type**: memory_vs_memory=30, none=120, request_override=24, superseded=26
- **n_constraints**: 1=4, 2=12, 3=47, 4=50, 5=78, 6=9
- **conditional**: False=146, True=54
- **n_distractors**: 10=60, 15=63, 5=77
- mean feasible / calendar-free slots (feasible cases): 0.292
- z3 cross-checked: 0/200

## test (600 cases)
- **bucket**: memory_conflict=90, no_slot=90, plain_feasible=270, request_override=72, superseded=78
- **gold_label**: conflict_clarify=90, feasible=420, no_slot_abstain=90
- **conflict_type**: memory_vs_memory=90, none=360, request_override=72, superseded=78
- **n_constraints**: 1=19, 2=51, 3=138, 4=153, 5=212, 6=27
- **conditional**: False=465, True=135
- **n_distractors**: 10=207, 15=208, 5=185
- mean feasible / calendar-free slots (feasible cases): 0.306
- z3 cross-checked: 0/600

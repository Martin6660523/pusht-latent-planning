# Experimental records

Each row in [episodes.csv](episodes.csv) describes one method on one test scene. [protocol.json](protocol.json) lists the 200 paired seeds. Seed 946159 was excluded before testing because the initial overlap already reached 80%. The next scene replaced it for all methods.

The gzip-compressed decision log contains one JSON object per method and scene. Steps store decision milliseconds, elapsed milliseconds, overlap, a language-call flag, chosen letter, phase and allowed letters, in that order. The path digest covers all actions and observed states. The example archive preserves those arrays for the three scenes in the film, with selected controller metadata. It omits raw language-server responses.

Run `python reproduce.py` at the repository root for the main table, [budget comparison](budgets.csv) and [paired tests](paired.csv). [Validation](validation.csv) and [the separate persistence study](persistence.json) use different splits from the formal evaluation.

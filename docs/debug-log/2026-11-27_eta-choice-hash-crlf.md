# 2026-11-27 — `eta_choice.json` sha256 "mismatch" on PC 2 is a line-ending artefact

**Symptom.** On the Linux PC 2, `sha256sum archive/P3_adaptation/eta_choice.json` gives
`41c216c7…c70543`, but `archive/P3_adaptation/eta_choice.sha256` (taken on Windows, 2026-11-26
20:15, before any P3 evaluation episode) records `242f37b4…9aed`. Taken at face value, the
hash-locked η parameters would look modified.

**Cause.** The file was hashed on Windows with CRLF line endings; git normalises text files to LF,
so the Linux checkout has LF. Re-encoding the Linux file LF → CRLF in memory
(`data.replace(b"\n", b"\r\n")`) gives exactly `242f37b4482f6acac1fb1769527ed79c473839565aaee1dbe08bc7d9eff09aed`.
The content is unchanged.

**Fix.** None to the file (it must not be modified). P4 (`archive/P4_dr_ceiling`) records both
hashes and the CRLF check; `scripts/p3_runner.py` now writes the LF sha256 of `eta_choice.json`
into every run json (`env.eta_choice_sha256`).

**Lesson.** Hash-locks on text files must say which line-ending convention was hashed (or hash a
canonical form, e.g. LF-normalised bytes or the parsed JSON re-serialised with sorted keys).

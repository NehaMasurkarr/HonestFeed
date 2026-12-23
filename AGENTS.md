# Project guidance

- Keep changes focused and code concise; prefer explicit, testable interfaces.
- Do not invent metrics, data properties, benchmark outcomes, or implementation status. Report only verified results.
- Treat the official dataset documentation as authoritative. Preserve its attribution and license terms; never commit raw or processed user-level data.
- Keep local development free: do not require paid APIs, hosting, or services. Prefer CPU-compatible defaults and deterministic seeds.
- Prevent temporal, user, and exposure leakage when constructing train/validation/test splits. Analyze randomized and standard exposure separately unless a documented evaluation design justifies combining them.
- Keep secrets in environment variables or local ignored files; never commit credentials.
- Before committing, run relevant tests and lint checks, inspect the diff, and make a small, descriptive commit. Do not report a check or result that was not run.
- Update documentation when commands, data assumptions, schemas, or evaluation methods change.

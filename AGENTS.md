# Agent Rules

- Automatically commit and push all code changes to GitHub (`origin/main`) after verifying them. Do not wait for the user to explicitly ask for it.
- Proceed directly with requested fixes, tests, commits, and pushes without asking for confirmation each time.
- If a push is rejected because the remote has newer automated EOD snapshot commits, rebase cleanly onto `origin/main` and push.
- On this Windows setup, if `python` or `git` is missing from `PATH`, use `C:\Users\Honey\AppData\Local\Programs\Python\Python312\python.exe` and `C:\Program Files\Git\cmd\git.exe`.
- When committing or rebasing without global git identity configured, pass `-c user.name="Honey-Rajput" -c user.email="honeyrajputmahiyaan@gmail.com"`.
- Keep local SQLite (`vdu_scanner/scanner_data.db`, `PRIMARY_DB=sqlite`) as the primary database, with Neon PostgreSQL as fallback and GitHub (`vdu_scanner/last_scan_snapshot.json`) as the free cross-user/cross-reboot sync layer (since Neon frequently exceeds quota and Turso is offline).
- In `vdu_scanner/database.py`, branch PostgreSQL-vs-SQLite SQL using the actual connection type (`isinstance(conn, PostgresConnectionWrapper)`), never just `Database_URL` presence.
- Normalize snapshot/DB date fields (e.g., `dry_start_date`, `dry_end_date`) to timezone-naive `pandas.Timestamp` before comparing against `df['Date']`.
- For scanner tabs reading `bulk_get_cached_ohlcv()`, pair with `sync_recent_ohlcv()` for fresh prices and a process-wide TTL cache for fast reloads.
- Preserve `.streamlit/config.toml` dark theme and explicit `[role="tab"]` descendant color rules in `vdu_scanner/utils.py` for Streamlit 1.68+ (React Aria) compatibility.
- Run `py_compile` on changed Python files and relevant `pytest` suites under `vdu_scanner/tests/` before committing and pushing.

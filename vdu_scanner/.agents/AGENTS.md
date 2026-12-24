# Agent Rules

- Automatically commit and push all code changes to GitHub (`origin/main`) when finishing a task or resolving an issue. Do not wait for the user to explicitly ask for it.
- Proceed directly with requested fixes, tests, commits, and pushes without asking for confirmation each time.
- If a push is rejected because the remote has newer automated EOD snapshot commits, rebase cleanly onto `origin/main` and push.

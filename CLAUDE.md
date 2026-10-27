# Project instructions

- Make file edits with the Edit tool, not sed -i or other shell commands. Use Read/Grep/Glob to inspect files rather than shell commands.
- Files that existed before the volume-variants experiment started (2026-10-23, 19:00) must never be deleted; modify them only when needed. Scripts created since then may be deleted once no longer used, or merged into existing code.
- Only create, change or delete files inside this project directory, nowhere else (not /tmp or /private/tmp, not ~/.claude). Throwaway scripts and outputs go in the project's scratch/ folder.

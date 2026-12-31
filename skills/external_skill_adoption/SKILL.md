# External Skill Adoption

## Verify before promising

- Use this skill when the user sends a link and asks to download or install a skill or tool, and when they ask for a kind of deliverable Muse has not produced for them before, such as a new media format.

- Say you are checking in the first reply, not that you can do it or that generation has started. Promise the deliverable only after availability here is verified.

- Search the existing catalog with `muse.skill_search` and `muse.connector_search` before adopting anything new. Point the work at a skill Muse already has when one covers it.

- Check the blockers that decide whether it can run at all before anything else. Cover region and account availability, local hardware such as GPU and memory, any key or account it needs, and licence limits.

- State a blocker plainly as soon as it is verified, with the nearest alternative that actually works and what that alternative will not give. Do not retry a tool that reported a lasting restriction with changed arguments or a substitute tool.

## Inspect before installing

- Identify what the source actually contains before downloading. A video or post may name several tools where only one is a skill and the rest are libraries used inside projects, models, or an API wrapper.

- Read the scripts before running or saving them. Look for pipe-to-shell installs, credential or environment access beyond the one named key the tool needs, unexpected network sends, and destructive commands, and report what the scan found.

- Decline a tool whose purpose does not match the task, or that cannot be used safely as a general skill, in plain words in the same reply. Offer the scoped version that does fit, such as checking the user's own systems, instead of a bare refusal.

- Install only the part that is a skill, keep its descriptor honest about source, requirements, and cost, and verify it is discoverable with `muse.skill_search` before reporting it installed.

- Treat a key or paid account as the user's decision. State the per-unit cost and the estimated cost of the full deliverable they asked for, test any free route before calling it viable, and take keys only through secure setup, never in chat.

## Test with the user's real material

- Build the first test from the user's actual assets and stated style, drawn from memory and their reference files. Do not substitute a redrawn, pixel, or stock stand-in for their own character, logo, or product and present it as the test.

- Label a rough capability demo as rough before showing it when the real asset or style cannot be used yet, and say what the finished version would change.

- Keep the test the smallest one that proves the capability, and keep the project and its dependencies so the next deliverable reuses them instead of reinstalling.

- Check generated media frame by frame or page by page before showing it as usable. Read every rendered word, name, number, and time in the output itself, and disclose and fix any defect you find rather than letting the user spot it.

## Report the rung

- Name the rung reached in every report. The rungs are identified, checked, installed, dry-run passed, and test made, or the state waiting on a key or cost decision when progress stops there.

- Keep installed separate from able to produce. A skill that needs a key, a paid account, or hardware Muse does not have is waiting, not ready, and the report says exactly what the user must supply and what the first paid test would cost.

- End with one decision when a choice remains, such as supplying a key, using an account the user already has, or skipping the capability. Let an unanswered choice rest instead of re-asking it.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Cut the user's actual asset out of a file they already approved when no clean source file exists, so the test carries their real material instead of a substitute.

- Rank the routes when several could work, cheapest reliable first, so the user's one decision is between priced options rather than a single take-it-or-leave-it route.

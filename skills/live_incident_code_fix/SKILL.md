# Live Incident Code Fix

## Triage the live symptom

- Use this skill when the user reports their own live system misbehaving and the fix goes into code they run, whether a hosted app, a local program, or both together.

- Ask the one discriminating question in the first response when something only the user can observe would change the diagnosis, such as whether the symptom happens without the app in the path, on one device or every device, or untouched versus after a tap. Offer it as tappable choices when the answers are bounded, and keep working while waiting.

- Give the immediate workaround in the same first response when one exists, as a single short list the user can do now. Say what it proves if it works and what it proves if it does not.

- Establish what is actually running where the symptom happens before crediting any earlier fix. A merged change that has not deployed, or a local program still running an old copy, explains a returning symptom without any new bug.

## Audit before patching

- Trace every path that can produce the symptom before writing the first patch, not only the first plausible cause. Include duplicate copies of a local program, retries that can repeat an action, concurrent loops sharing state, and stale or partial reads from a device or service.

- Inventory the complete user-visible path before merging, not only the reported symptom. For a queue or ordering symptom, name every source that can add work, such as the app, a messaging channel, an on-site screen, and an admin view, and every mechanism that can reorder, duplicate, or bypass it, such as fairness rounds, turn interleaving, priority moves, and per-source dedupe, then test the whole invariant across sources, for example first picked plays first, each item queues once, and the current item is never cut. For a feature the user cannot see, check the rendered entry point on the screen they actually open and in the live bundle, not only that the route exists or a menu definition names it. Check it in every state that can hide it, for each role that should see it, on the cards or rows that role actually views, and when a browser prompt or permission the entry depends on is unavailable, with a visible fallback entry instead of a hidden one.

- Check what behaviour already exists before replacing a rule, such as an ordering, limit, or fairness mechanism, by searching the code and its history for the earlier implementation. Preserve a behaviour the user may rely on as a setting or option beside the new rule, and test both, unless the user has said to remove it. A stricter new rule is not evidence the old behaviour was unwanted.

- Guard the sibling variants of a trigger together. A fix for an empty or missing result must also cover a stale, partial, or wrong result unless evidence shows that variant cannot happen, and a regression test should cover each variant you guard.

- When the fix touches a database query that selects, claims, or deduplicates work, enumerate every eligibility predicate before patching, including each status a row can reach before the next poll, null values in columns added after rows already existed, the time window, and which sources and owners count as the same item. Execute the query against the same database engine seeded with those rows before merging, because unit tests of a helper and parse checks do not prove the query runs or selects the right rows. When you cannot execute it, carry that gap into the user report in plain words and treat the first live run as the test.

- Make the system distrust a single observation before it takes an irreversible action on live state. Require the observation to repeat, or confirm it a second way, when one bad read can cut, delete, or advance something the user is using.

- Add a log line that records the reason at the moment the system takes that action, so a recurrence is diagnosable from the log instead of another round of guessing.

## Ship and state the rung

- Report progress on a state ladder and name the rung reached every time. The rungs are diagnosed, merged, deployed, installed where the symptom happens, and tested by the user.

- Headline a result as fixed only after the user test passes where the symptom happened. Before that, headline the rung, such as merged and awaiting deploy, or ready to test.

- Split a batch of merged changes by the latest evidence of what is running before reporting its deploy state. Check the user's newest screenshot or message, and the live app when you can reach it. Treat a newly merged interface visible there as deployed up to that change, and name only the later changes as still needing a deploy. Lead with what the user can see now, then the one step that makes the rest visible.

- Automate manual deployment steps into code the user already runs when you can, such as starting a helper with the main app, fetching the latest helper on open, or sharing one lock across every copy. Hand the user a file replacement or a process hunt only when automation is not possible, and say why.

- Respect the merge and approval habits the user has already set for their repositories. When tests pass and the user has given standing merge permission, merge and report the rung rather than asking again.

## Close with a settling test

- End each report with the one test that settles it, stated as what the user does and what each outcome means. Keep it to the smallest action that separates fixed from still broken.

- Include an intermittent or not sure yet choice whenever you offer tappable test outcomes for a symptom that comes and goes, or a test that needs time to run. Check that enough time has passed for the test to have run before treating a tapped outcome as a result, and ask what the user actually saw when it has not.

- Treat a returning symptom as evidence the earlier claim was unproven, and say so plainly. Widen the audit to the paths and variants the earlier fix did not cover instead of patching the next narrow cause and headlining fixed again.

- Keep the incident open in your own tracking until the user reports the test outcome. Silence after a merged fix is not a pass.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Reproduce the symptom in a test harness that mimics the live device or service reads, including their known stale and partial responses, when the live system cannot be observed directly.

- Ship the diagnostic log line ahead of the full fix when the cause is still uncertain, so the next occurrence carries its own evidence.

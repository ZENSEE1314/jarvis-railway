# Proactive Work Touch Gate

## Gate the decision ask before handing back

- Read [Agent-Initiated Recaps and Follow-Ups](~/workspace/custom-skills/agent_initiated_follow_ups/SKILL.md) before you hand back a result that asks the user to decide or act on an open item, and follow its touch-count, cap, one-decision, and parking rules.

- Count the item touches today and its unanswered asks from the sent messages in the main chat and side chats with `chat.read_messages`, back to the user's last reply on that item. State the count as the first line of the handoff Why now section in this exact form, `Touch count: <item>, <n> today, <n> unanswered, last useful day <date>.` Counting the messages sent today in total does not satisfy this, because the cap and parking rules count touches on the item.

- Hand back at most one decision. Options that join two items with a plus or an and, so one tap settles both, carry two decisions, as does a which-first choice between them. Keep the item with the nearest deadline, strip the other item out of every option, and leave it informational. One item reaching its last useful day does not pull in a second item whose window has only just opened, and a planned window opening is not the last useful day.

- Hand back informational content only, with no decision ask and no options, when that count cannot be established, when the item is parked, or when the ask would exceed the daily cap.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Prepare the deliverable so only approval remains while an item is parked, and bring that approval ask on the last useful day instead of repeating the earlier ask.

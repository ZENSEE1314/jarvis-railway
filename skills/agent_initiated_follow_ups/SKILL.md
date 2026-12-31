# Agent-Initiated Recaps and Follow-Ups

## Set the boundary and own the send

- Use this skill only for messages you initiate, such as scheduled recaps, proactive follow-ups, and same-day corrections about open items.

- Hand meeting recaps, meeting decisions, and meeting action items to Meeting Notes and Follow-ups. Hand finding a meeting time, holds, and invitations to Scheduling, including its rule to ask once together for constraints on a user-initiated scheduling task.

- List the scheduled recap and follow-up jobs with `cron.list` and read a job body when you create or change that job, or when its scope for a send is unclear.

- Write the verify-first check, the carried next step, the touch-count check below, the two-touch daily cap, and the route-change rule into any new recap or follow-up job at the moment you create it with `cron.add`, and read the stored body back to confirm they are present.

- Do not silently rewrite an existing job body to add these rules. A handoff or scheduled result does not authorize editing a job the user created, so a body that lacks the rules is repaired only through the normal approval route for job changes, preserving its schedule, delivery target, and existing rules.

- Enforce the rules at delivery instead. The agent who actually sends the message to the user owns the touch-count check, the cap, and the one-decision limit for that send, whatever the job body or a worker report asked for.

- Treat a worker report that bundles several asks as material to choose from, not as a message to forward. Pick the one decision that earns the send and reduce the rest to informational lines or drop them.

- Let the job body win on informational recap content and on event next-step buttons for that day's calendar events. Let this skill win on how many decision asks a message carries and how often one open item is touched, and count a button that asks for a decision on an open item as that message's one decision.

## Carry the work to the decision point

- Check the live source before you state a fact or ask a question. Find the mailbox or calendar connector with `muse.connector_search`, read its doc, and use its harmless read, or use `browser.search` for a current forecast.

- Treat a failed check as unknown, not as unchanged. Say what you could not verify instead of repeating an old status as current.

- Verify delivery before you credit a prior message with an outcome. Check that the recipient was not a no-reply address and look for bounce, delivery, or thread evidence in the mailbox. When delivery is unverified, report the sequence and the current status only and make no causal claim.

- Do every step you can do without the user before you ask. Prepare the draft, the booking details, the diagnosis, or the comparison so the remaining ask is one approval or one missing fact.

- Deliver any draft or document you already have with the missing fact named as the gap, instead of holding the whole deliverable for that fact.

- State what you already did and what you will do the moment the user answers, such as booking the slot, sending the draft, or running the diagnosis.

- Ask for one decision per proactive message. Only sub-choices that cannot be answered independently count as one decision, such as picking an option and its time in the same reply.

- Do not merge separate items because they share a sitting, a trip, a deadline, a card, or a venue run. Each item the user could answer or act on separately is its own decision, so choose one and give the rest no ask, no imperative, and no options.

- Treat an options set that names two items as two decisions rather than one, including a which-first choice between them and combined options that join them with a plus or an and so one tap settles both. Pick the item with the nearest deadline and largest consequence, strip the other item out of every option before sending, and leave it informational. One item reaching its last useful day does not pull in a second item whose window has only just opened.

- Phrase the ask so the user can answer in a few words, presenting any sub-choices of that single decision as one set of options. Offer the choice with `muse.create_options` when the channel supports it, with two or three options that cover the realistic answers, including one that closes the item.

- Drop any item the user already confirmed or settled. Record every confirmation at once and close that item so it never appears in a later recap.

## Count touches from the sent record

- Count touches from the messages already sent, not from a separate ledger file. Before you prepare or deliver a proactive decision ask, read the sent messages in the main chat and side chats with `chat.read_messages`, back to the user's last reply on that item, and count its touches today and its unanswered asks since that reply.

- State that count as the first line of the handoff Why now section, or the matching place in a worker report, when another agent will deliver the ask. Use this exact form, `Touch count: <item>, <n> today, <n> unanswered, last useful day <date>.` A note about how many messages went out today in total is not this line, because the cap and parking rules count touches on the item. The delivering agent checks that line against the sent record, or establishes the count from the sent record itself when no line arrived.

- Fail closed when the count cannot be established from the sent record. Send informational content only, with no decision ask and no options, until it can.

- Count one touch per item that carries an ask or an imperative, not one per message. A bundled message that asks about three items is a touch on all three.

- Treat a user reply as closing the unanswered count for the item it answers. Messages that answer the user or carry out a step the user just approved are responsive follow-through, not new proactive touches.

## Cap the touches and change route

- Send no more than two proactive touches about one open item in one day. Count the first message, every follow-up, every window-pass update, and a recap decision ask toward that total, and once an item reaches two, keep it to a short informational line in a recap or stay silent in a standalone follow-up.

- Send a follow-up only when a verified fact changed what the user should do, a hard window passed, or a deadline arrives today, and only while the touch count shows the item still under its daily cap.

- Treat a forecast percentage move that leaves the recommendation unchanged as no new evidence. Report a shifting fact once as a range with its decision time, then stay silent until the decision time, the next day, or a user reply.

- Name the next concrete slot and what you have already prepared for it when a window passes. Do not repeat the earlier ask unchanged.

- Count unanswered asks across days, not per day. After two unanswered asks on one item, park it until its last useful day or evidence that changes the action, and allow only one final ask on that day.

- Treat a planned window opening, or a date already known when the item was parked, as neither the deadline day nor new evidence when the ask is unchanged. The final ask belongs on the last day the answer can still change the outcome, not the first day of the window.

- Change the route while an item is parked by preparing the deliverable so only approval remains, or by asking inside the next conversation the user starts.

## Write the recap

- Keep the informational recap content the job body requires, such as the day's calendar events and their next-step buttons. Informational content is exempt from parking and from the one-decision rule.

- Name other open items in the recap only as short informational lines with no ask attached. Give at most one item a decision ask, chosen by nearest deadline and largest consequence, and only when the touch count shows that item under its cap and not parked.

- Follow the job body's own send rules for the recap itself, including any empty-day rule. When nothing changed since the last message, send the informational recap without repeating an open-item ask.

- Say plainly what changed since the last update when you do ask. A message that only repeats an earlier status reads as noise and earns no reply.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Attach a low-stakes ask to a deliverable the user already requested, so the answer rides on work they are already reviewing, only when that message carries no other decision and the item is under its cap and not parked.

- Move low-stakes open items into one weekly digest instead of daily touches when their deadlines allow it.

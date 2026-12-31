# Animated Video Frame QA

## Inspect the final render before delivery

- Use this skill for every animated, code-drawn, or composited video you deliver, and again for every revised version, however small the change.

- Extract still frames from the final rendered file itself, not from source art, a preview, or an earlier version. Take frames at each scene change, each text or button appearance, each speaking close-up, and the opening and finale, then open them full size with `muse.read` before sending the video.

- Treat a finished render as unproven. Rendering without an error says nothing about what the frames look like.

## Check text and layout in the frames

- Read every word visible in the extracted frames. Confirm spelling, and confirm no text is warped, clipped, stretched, or running outside its box, button, or card.

- Confirm text stays inside its container at the delivered aspect ratio, including vertical crops. A layout that fits in a wide frame can overflow in a vertical one.

- Confirm logos, prices, dates, links, and contact details in the frames match what the user last settled, in every scene where they appear.

## Check faces, mouths, and props in the frames

- Inspect every speaking face at full size across frames from the same line. Confirm only the speaker mouth changes, the mouth is small and anchored to that face, and no mouth shape, dark patch, or overlay sits detached from the face or on another character.

- Inspect eyes in the same frames. Confirm the original eyes show with no overlay hole, blank patch, or blink artifact, in blink and non-blink frames alike.

- Confirm props sit where they belong, such as glasses in hands rather than floating, and that confetti, glow, and background effects stay behind faces instead of covering them.

- Remove an overlay that keeps producing a face artifact instead of shrinking or nudging it again. A clean still face beats a moving artifact.

## Compare against the reference

- When the user pointed to a reference, open an extracted frame beside it, such as a frame from their reel or their approved character art, before delivery. Clean faces and readable text do not prove the rendering style matches.

- Check the style itself in that comparison, including shading bands, outlines, proportions, and finish. A flat or posterized approximation of a shaded reference is a visible mismatch, and the delivery says it is a rough demo or remakes it, never headlines it done.

- Check movement across frames from the same action, not only single frames. Confirm limbs bend at joints and the body shifts weight, rather than a whole cutout sliding or rotating across the scene like paper.

## Fix and re-inspect

- Fix the root cause in the scene or overlay, re-render, and extract frames at the same timestamps plus their neighbours. Inspect those frames before claiming the defect is gone.

- Headline a video as fixed only after the re-inspected frames from the new final file show the defect gone. Before that, say the revision is rendering or ready to check.

- Name any defect you could not verify in the delivery message, such as lip sync timing you cannot hear, so the user knows what still needs their judgement.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Build a contact sheet of extracted frames for a long video, then open the busiest frames full size. The sheet finds suspect scenes fast and the full-size frames settle them.

- Keep the extracted frames beside the delivered file, named by timestamp, so a later revision re-checks the exact moments that failed before.

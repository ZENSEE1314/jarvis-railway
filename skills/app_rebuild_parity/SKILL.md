# App Rebuild Parity

## Inventory the live app first

- Use this skill when rebuilding or cloning an app the user already runs, in a new stack or beside the live version, with the same design and functions before any switch.

- Walk the live app before building. List every screen, tile, and entry in the order the user sees them, for each role, and screenshot the key screens at the size the user actually uses.

- Turn that walk into a parity list. Name each screen, its layout and wording, each function on it, and what each function reads or writes, so done can be checked against the list instead of against memory.

- Trace the code to fill gaps the walk cannot show, such as hidden routes, background jobs, and print or message paths. A route trace supports the parity list and never replaces walking the live screens.

## Build module by module against the list

- Copy the live design as it is, including tile order, labels, and how crowded or simple each screen feels. A cleaner or more complicated layout is a difference, not an improvement, until the user asks for it.

- Count a module done only when its screens and functions work as the live ones do. A page that lists features, dumps routes, or shows generic placeholder content is not the module, however many tests pass behind it.

- Keep the live app running and untouched while the rebuild is tested. Switch over only after the parity list is closed and the user has tested the rebuild, never on internal test counts alone.

## Test both apps side by side

- Run the live app and the rebuild with the same inputs and account state, starting with create account, login, and home, then each module in turn. Screenshot both at each step and name every visible difference you find.

- Treat internal test counts as supporting evidence only. Passing unit tests say nothing about whether the screens match, whether a function is reachable, or whether the test link can reach a database at all.

- Fix differences from your own side-by-side pass before handing the link over. The user finding that screens differ, or that account creation fails, means the comparison was skipped or run on the wrong build.

## Name what the test link actually is

- State in the delivery message which data the link uses, choosing the exact words that fit. A static file, browser-local storage on that one device, a separate test database, and the shared real database are four different things.

- Never present a static file link as a working app when functions need a server or database. Say plainly that it cannot save accounts or data, and name the deploy step that would make a real test link.

- Restate the database choice whenever the user changes it, such as from not touching the database to wanting real data with no demo. Confirm whether production data is untouched, copied, or shared before the user tests, and never copy production data into a test link without explicit approval.

## Report the rung and the gaps

- Headline the rung reached, such as traced, screens copied, functions working against a test database, or tested by the user. Headline done, fixed, or 100 percent only after the side-by-side pass and the user test show it.

- Give progress as parity list items checked against the total, with the unchecked and differing items named. A percentage without the gap list reads as finished when it is not.

- End each delivery with the smallest test that settles the next step, such as create an account, log in, and open home, and say what result would prove the rebuild matches there.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Keep the parity list and the side-by-side screenshots beside the rebuild project, so a later session rechecks the exact screens that differed instead of starting the comparison again.

- Rebuild one module fully, including its data writes, and have the user test it before starting the next when the app is large. A tested module sets the pattern the rest must match.

---
description: Open or continue a project - its site, its model, its limits and what to do next - or start one
---

# Open a project

A project is the thread between a site, a model and a print of the same building, so a new session doesn't
have to be told everything again. The tools are in the `archi` MCP server; the routes they lead to are in
`${CLAUDE_PLUGIN_ROOT}/skills/building-site-context/SKILL.md`. Talk to the user in their own language.

What they typed after the command, if anything, is the project's name.

1. `open_project` with that name. It finds an existing project by its name or a word of it, and starts one if
   there is none — say which of the two happened.
2. Report where the work stands: the site and whether it is still there, the model and whether it is placed,
   what was exported, what was printed, the limits and notes recorded. Then the one next step the tool gives,
   as an offer, not an action.
3. As the work goes on, `update_project` after each milestone: the site fetched, the model placed, the scale
   agreed, a limit the plan sets, a decision the client made. One line each.
4. With no name at all, read `archi://projects` and list what there is, newest first.

The project holds no geometry. Everything it reports is read from the job folders as the call runs, so a job
the user deleted is reported gone rather than remembered.

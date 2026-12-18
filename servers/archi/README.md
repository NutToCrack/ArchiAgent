# archi

Local stdio MCP server: it builds the surroundings of a project in Poland from open data,
reads IFC exports from Archicad or Revit, and writes CAD files, maps to scale and printable
parts into the job folder. It never changes a source export and never talks to the printer.

Run it the way the plugin does:

```bash
ARCHI_HOME=/path/to/archi uvx --from servers/archi archi
```

`ARCHI_JOBS_DIR` was the variable's name before 0.9.0 and is still read.

See the repository README for the tools, the job folder layout and the limits.

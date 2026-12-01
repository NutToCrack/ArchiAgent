# archi-print-prep

Local stdio MCP server that turns an IFC export from Archicad or Revit into printable
scale-model parts. It reads the source model, writes only to the job folder and never
talks to the printer.

Run it the way the plugin does:

```bash
ARCHI_JOBS_DIR=/path/to/jobs uvx --from servers/print_prep archi-print-prep
```

See the repository README for the tools, the job folder layout and the limits.

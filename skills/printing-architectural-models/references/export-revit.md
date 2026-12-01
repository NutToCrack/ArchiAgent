# Exporting IFC from Revit

Revit's MCP server does not export IFC, so this step is manual. Menu names below are from recent Revit
versions; if Revit 2027 labels something differently, the user should look for the nearest match.

1. Open the model. To print only part of it, open a 3D view that shows just those elements.
2. Choose **File > Export > IFC**.
3. Pick a setup based on **IFC4 Reference View** (IFC2x3 Coordination View 2.0 also works), then
   **Modify setup…**:
   - General: turn on **Split walls, columns, ducts by level**, so each piece belongs to one level and floors
     separate cleanly.
   - Additional Content: turn on **Export only elements visible in view** when you filtered the view in step 1.
   - Property Sets: turn on **Export base quantities**, so wall widths travel with the model.
   - Level of Detail: Low or Medium is enough for printing and keeps the file small.
4. Save the file into the Archi jobs folder's `inbox` subfolder. The folder path is shown by
   `archi-print-prep:inspect_model` when it finds no export.

Revit runs only on Windows. Revit's MCP server can also export views as JPG, which covers quick visuals before
printing.

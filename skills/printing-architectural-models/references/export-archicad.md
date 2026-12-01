# Exporting IFC from Archicad

Archicad's MCP server does not export IFC, so this step is manual. Menu names below are from recent
Archicad versions; if Archicad 30 labels something differently, the user should look for the nearest match.

1. Open the project and, if only part of it should print, open a 3D view or a plan with just those elements
   visible.
2. Choose **File > Save As…** and set the file type to **IFC Files (*.ifc)**.
3. Pick the translator. A general IFC4 translator works; Coordination View 2.0 (IFC2x3) also works.
4. Under elements to export, choose **Entire Project**, or **Visible elements** when the view was filtered in
   step 1.
5. Save the file into the Archi jobs folder's `inbox` subfolder. The folder path is shown by
   `archi-print-prep:inspect_model` when it finds no export.

Tips that make printing easier:
- Leave out furniture, MEP, zones and annotation layers before exporting. Archi drops most of them anyway, but a
  smaller file loads faster.
- Keep walls and slabs as composites or basic structures with real thicknesses: Archi reads the layer
  thicknesses to find thin walls.
- Make sure each element sits on the right story; Archi splits removable floors by story.

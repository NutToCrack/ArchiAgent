# archi-image

The Archi server that turns architectural drawings into a building model: vectors in, IFC out.

It is a second server on purpose. The print server (`archi`) stays light enough that every install keeps
working; the raster route here — a scan or a photograph of a drawing — needs a neural network and torch behind
it, which is gigabytes, so it is the `scans` extra rather than a dependency. A drawing that is already vectors
(a DXF, or a PDF drawn in CAD) is read without any of that.

What it claims: a **measured draft of the existing state**, with every uncertain value marked as guessed. The
architect checks it. It is not a survey.

Install the raster route beside it:

```
uv pip install "archi-image[scans]"
```

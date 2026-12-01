# OpenLayers Frontend [Beta]

TIAToolbox supports an OpenLayers-based frontend viewer.

There are currently two ways to use the OpenLayers frontend:

- `show-wsi` uses the legacy OpenLayers viewer and loads the slide when the
  command is started.
- `visualize-beta` launches the experimental dynamic OpenLayers viewer, where
  slides and overlays can be loaded or changed after the viewer has started.

The experimental viewer is being developed separately so that new viewer
functionality can be tested without changing the existing `show-wsi` workflow.

## Normal users

Normal TIAToolbox users do not need Node.js, npm, Vite or `node_modules`
to run either viewer.

The generated JavaScript and CSS files are included in the Python package, so
TIAToolbox can be installed and both OpenLayers viewers can be used directly
through the `show-wsi` and `visualize-beta` commands.

The npm/Vite setup described below is only required when developing or
rebuilding the OpenLayers frontend.

## Running the legacy viewer

The legacy OpenLayers viewer is launched using `show-wsi`.

Run `show-wsi` with the path to a whole slide image:

```bash
tiatoolbox show-wsi --img-input /path/to/slide.svs
```

Multiple image paths can also be provided to display a slide together with
additional layers. Each path is provided using a separate `--img-input`
option:

```bash
tiatoolbox show-wsi \
  --img-input /path/to/slide.svs \
  --img-input /path/to/overlay.png
```

Names can also be assigned to the layers using `--name`. If names are
provided, the number of names must match the number of image paths:

```bash
tiatoolbox show-wsi \
  --img-input /path/to/slide.svs \
  --img-input /path/to/tissue-mask.png \
  --img-input /path/to/semantic-segmentation.db \
  --name slide \
  --name tissue-mask \
  --name semantic-segmentation
```

Annotation layers can also be coloured using `--colour-by` together with
`--colour-map`. For example:

```bash
tiatoolbox show-wsi \
  --img-input /path/to/slide.svs \
  --img-input /path/to/tissue-mask.png \
  --img-input /path/to/semantic-segmentation.db \
  --img-input /path/to/nucleus-detections.db \
  --name slide \
  --name tissue-mask \
  --name semantic-segmentation \
  --name nucleus-detections \
  --colour-by type \
  --colour-map categorical
```

The slide and any additional layers are loaded when the server starts.

This viewer uses the legacy OpenLayers frontend files and keeps the existing
`show-wsi` behaviour.

## Running the experimental dynamic viewer

The experimental OpenLayers viewer is launched using `visualize-beta`.

Slides and overlays can be provided using a base directory containing
`slides` and `overlays` subdirectories:

```text
/path/to/data
├── slides/
└── overlays/
```

Launch the viewer using:

```bash
tiatoolbox visualize-beta --base-path /path/to/data
```

The slide and overlay directories can also be provided separately:

```bash
tiatoolbox visualize-beta \
    --slides /path/to/slides \
    --overlays /path/to/overlays
```

When directories are provided, all the supported files they contain are made available in
the Files panel in the top-left corner of the viewer.

Select a slide from the slide dropdown to load it. The available files can be
searched by name, and a different slide can be selected at any time without
restarting the viewer.

Once a slide is loaded, matching overlays are made available in the overlay
dropdown. An overlay is considered a match when its filename contains the
filename stem of the selected slide. The available overlays can also be
searched by name. Multiple overlays can be loaded and managed using the Layers
panel.

Use **Clear Overlays** to remove all overlays while keeping the current slide
loaded. Use **Clear Slide** to remove the slide and its overlays and return the
viewer to its empty state.

### Annotation overlays

Annotation overlays loaded through the Files panel can be managed using the
Annotations panel.

Annotation types are grouped by their loaded annotation layer. Each type can
be shown or hidden, assigned a colour and given a different fill opacity.

Annotations can be coloured by **Class**, **Property** or **Class + Property**.
Property colouring uses the selected continuous colour map and shows the
property range in the Annotations panel. Only numeric properties available in
all loaded annotation layers are shown.

**Class + Property** shows one selected class and colours it by a numeric
property. Other annotation classes are hidden while this mode is active.

In **Class** and **Property** modes, **Select all** and **Deselect all** can be
used to change the visibility of all annotation types at once.

Fill opacity can be adjusted in all three display modes. Enable **Link opacity**
to apply the same opacity to all loaded annotation classes. When it is disabled,
only the changed class is affected.

Selecting an annotation highlights its geometry and shows its layer and
properties in a movable information card. Closing the card removes the
highlight.

Annotation inspection can be enabled or disabled in Settings. Enable
**Multiple annotation selection** to keep multiple annotation cards and
highlights open at once.

Default annotation colours can be provided using a JSON file in the root of
the overlay directory. The filename must end in `config.json`, for example
`annotation_config.json`:

```json
{
    "color_dict": {
        "Tumour": [214, 39, 40, 255],
        "Stroma": [31, 119, 180, 255],
        "Inflammatory": [44, 160, 44, 255]
    }
}
```

Types not included in `color_dict` are assigned colours automatically.

In **Class** mode, the **Export colours** button downloads the colours for the
currently loaded annotation types as `annotation_config.json`. This file can be placed in the
overlay directory and reused when the viewer is started again.

Exported colour files also save colours separately for each annotation layer.
`color_dict` provides the default colours.

In **Class** mode, use **Import colours** to load colours from a JSON annotation
configuration file.
Both `color_dict` and `layer_color_dicts` are supported. Layer-specific colours
take priority over `color_dict`. Colours for classes or layers that are not
currently loaded are ignored.

In **Class** mode, the **Palette** control can recolour loaded annotation
classes using **Automatic** or Matplotlib Set1, Set2, Set3, Dark2, Accent,
Paired, tab10, tab20, tab20b and tab20c.

Automatic and named palettes assign colours consistently across the currently
loaded classes. Similar colours are spaced apart where possible, and if the
selected palette does not have enough colours, colours from the other
qualitative palettes are used instead of repeating them.

Colours loaded from a configuration file, manually changed or imported are
shown as **Custom**.

In **Property** and **Class + Property** modes, the **Colour map** control
supports viridis, plasma, inferno, magma, cividis and turbo.

The viewer can also be launched without predefined directories:

```bash
tiatoolbox visualize-beta
```

In this case, the viewer starts empty without configured slide or overlay
directories.

A different port can be specified using `--port`:

```bash
tiatoolbox visualize-beta \
    --base-path /path/to/data \
    --port 5001
```

The experimental viewer stores the current slide, position and zoom level in
the URL. A saved viewer URL can therefore be reopened to restore the slide and
view state.

### Snapshots

Use the camera button in the bottom toolbar to save the current view as a
PNG. By default, the PNG stores the slide and overlay paths, position,
zoom, rotation, scale bar settings and annotation display settings.

Under **Settings → Snapshot**, choose whether to include the visible scale
bar. Anyone with the PNG can read the saved paths and settings. Turn off
**Include viewer state in PNG** to save just the image.

Use **Files → Load Snapshot** to open a snapshot PNG from any folder. You can also drag one snapshot PNG onto the
viewer.

TileServer needs the original slide and overlay files to restore the view.
If you move the dataset, update `--base-path` and keep the same filenames
and folders under `slides/` and `overlays/`.

These features are currently part of the experimental `visualize-beta`
command and do not change the behaviour of `show-wsi`.

## For Developers

Node.js and npm are required when changing or rebuilding the OpenLayers frontend.

Check that they are installed with:

```bash
node --version
npm --version
```

The existing `show-wsi` viewer is kept separately as the legacy viewer, while
the experimental dynamic viewer uses the main OpenLayers frontend files.

The shared frontend tooling files are:

- `package.json` defines the frontend dependencies and build commands.
- `package-lock.json` records the exact dependency versions installed by npm.

### Legacy viewer

The legacy viewer files are:

- `src/main_legacy.js` contains the OpenLayers viewer used by `show-wsi`.
- `src/style_legacy.css` contains the legacy viewer styling.
- `vite.legacy.config.js` defines how the legacy viewer is built.

The generated files for the legacy viewer are:

```text
tiatoolbox/data/visualization/static/openlayers/viewer_legacy.js
tiatoolbox/data/visualization/static/openlayers/viewer_legacy.css
```

These are served when `show-wsi` is used.

The legacy viewer template is:

```text
tiatoolbox/data/visualization/templates/index_legacy.html
```

### Experimental viewer

The experimental viewer source is split into the following files and directories:

- `src/main.js` owns the application-level viewer state and coordinates the
  map, slide and overlay lifecycle, and the frontend feature controllers.
- `src/api/` contains TileServer request helpers for dynamic slide and overlay
  operations.
- `src/components/` contains reusable interface components, such as the
  searchable file selector.
- `src/controls/` contains the map, grid, scale bar and overview map
  controllers.
- `src/panels/` contains the Files, Layers, Annotations and Settings panel controllers.
- `src/utils/` contains shared annotation colour, colour and path helpers.
- `src/style.css` imports the experimental viewer styles.
- `src/styles/` contains the experimental viewer styling split by feature.
- `vite.config.js` defines how the experimental viewer is built.

`src/main.js` remains responsible for coordination between features. The
extracted modules keep individual feature logic separate and receive the state
and callbacks they need from the main viewer rather than owning the overall
application state.

The generated files for the experimental viewer include:

```text
tiatoolbox/data/visualization/static/openlayers/viewer.js
tiatoolbox/data/visualization/static/openlayers/viewer.css
tiatoolbox/data/visualization/static/openlayers/textOverlay-<hash>.js
```

Additional hashed JavaScript files may be generated by Vite and should be kept
with `viewer.js`.

These are served when `visualize-beta` is used.

The experimental viewer template is:

```text
tiatoolbox/data/visualization/templates/index.html
```

### TileServer

Both viewers share the same TileServer implementation in:

```text
tiatoolbox/visualization/tileserver.py
```

`TileServer` uses its `legacy` option to select the appropriate frontend and
session behaviour.

`show-wsi` starts the TileServer with:

```python
legacy = True
```

`visualize-beta` starts the TileServer with:

```python
legacy = False
```

The experimental viewer also uses:

- `tiatoolbox/cli/visualize_beta.py` to provide the `visualize-beta` command.
- Dynamic TileServer routes in `tiatoolbox/visualization/tileserver.py` for
  listing, loading and removing slides and overlays while the viewer is
  running.

## Building the frontend

Run the frontend development commands from:

```text
tiatoolbox/visualization/openlayers/
```

Install the dependencies with:

```bash
npm ci
```

This installs the exact versions recorded in `package-lock.json`.

### Building the legacy viewer

After changing `src/main_legacy.js` or `src/style_legacy.css`, rebuild the
legacy viewer with:

```bash
npm run build:legacy
```

This updates:

```text
viewer_legacy.js
viewer_legacy.css
```

The legacy build does not remove the generated experimental viewer files.

### Building the experimental viewer

After changing `src/main.js` or any of the experimental modules or styles under
`src/`, rebuild the experimental viewer with:

```bash
npm run build
```

This updates:

```text
viewer.js
viewer.css
```

The build may also generate hashed JavaScript files such as
`textOverlay-<hash>.js`.

The experimental build does not remove the generated legacy viewer files.

If changes affect both viewers, both builds can be run:

```bash
npm run build:legacy
npm run build
```

The generated JavaScript and CSS files should be committed together with their
source changes.

Do not edit the generated JavaScript or CSS files directly because they are
generated by Vite.

After rebuilding the frontend, return to the root of the TIAToolbox repository:

```bash
cd ../../..
```

Test the legacy viewer with:

```bash
tiatoolbox show-wsi --img-input /path/to/slide.svs
```

Test the experimental viewer with:

```bash
tiatoolbox visualize-beta --base-path /path/to/data
```

If the OpenLayers or ol-ext version needs to be changed, update it with npm
and then rebuild both viewers as required. For example:

```bash
cd tiatoolbox/visualization/openlayers/
npm install --save-exact ol@<version>
npm run build:legacy
npm run build
```

This updates the recorded dependency version and rebuilds the generated
frontend files using the new version.

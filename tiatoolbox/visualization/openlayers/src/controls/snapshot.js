import { getFileStem } from "../utils/paths.js";

// Capture the visible scale bar state before moving the map target.
function getScaleBarSnapshot(map, scaleBarElement) {
    if (
        scaleBarElement === null ||
        scaleBarElement.classList.contains(
            "viewer-control-hidden",
        )
    ) {
        return null;
    }

    const targetElement = map.getTargetElement();
    const inner =
        scaleBarElement.querySelector(
            ".ol-scale-line-inner",
        );

    if (
        targetElement === null ||
        inner === null
    ) {
        return null;
    }

    const targetRect =
        targetElement.getBoundingClientRect();

    const outerRect =
        scaleBarElement.getBoundingClientRect();

    const innerRect =
        inner.getBoundingClientRect();

    const outerStyle =
        window.getComputedStyle(
            scaleBarElement,
        );

    const innerStyle =
        window.getComputedStyle(inner);

    return {
        x: outerRect.left - targetRect.left,
        y: outerRect.top - targetRect.top,
        width: outerRect.width,
        height: outerRect.height,
        backgroundColour:
            outerStyle.backgroundColor,

        inner: {
            x: innerRect.left - targetRect.left,
            y: innerRect.top - targetRect.top,
            width: innerRect.width,
            height: innerRect.height,
            text: inner.textContent.trim(),
            colour: innerStyle.color,
            font:
                `${innerStyle.fontWeight} ` +
                `${innerStyle.fontSize} ` +
                `${innerStyle.fontFamily}`,
            borderTopWidth:
                Number.parseFloat(
                    innerStyle.borderTopWidth,
                ) || 0,
            borderRightWidth:
                Number.parseFloat(
                    innerStyle.borderRightWidth,
                ) || 0,
            borderBottomWidth:
                Number.parseFloat(
                    innerStyle.borderBottomWidth,
                ) || 0,
            borderLeftWidth:
                Number.parseFloat(
                    innerStyle.borderLeftWidth,
                ) || 0,
            borderTopColour:
                innerStyle.borderTopColor,
            borderRightColour:
                innerStyle.borderRightColor,
            borderBottomColour:
                innerStyle.borderBottomColor,
            borderLeftColour:
                innerStyle.borderLeftColor,
        },
    };
}

// Draw the captured scale bar onto the map canvas.
function drawScaleBar(canvas, scaleBar) {
    if (scaleBar === null) {
        return;
    }

    const context =
        canvas.getContext("2d");

    if (context === null) {
        return;
    }

    context.fillStyle =
        scaleBar.backgroundColour;

    context.fillRect(
        scaleBar.x,
        scaleBar.y,
        scaleBar.width,
        scaleBar.height,
    );

    const inner = scaleBar.inner;

    context.fillStyle =
        inner.borderTopColour;

    context.fillRect(
        inner.x,
        inner.y,
        inner.width,
        inner.borderTopWidth,
    );

    context.fillStyle =
        inner.borderRightColour;

    context.fillRect(
        inner.x +
            inner.width -
            inner.borderRightWidth,
        inner.y,
        inner.borderRightWidth,
        inner.height,
    );

    context.fillStyle =
        inner.borderBottomColour;

    context.fillRect(
        inner.x,
        inner.y +
            inner.height -
            inner.borderBottomWidth,
        inner.width,
        inner.borderBottomWidth,
    );

    context.fillStyle =
        inner.borderLeftColour;

    context.fillRect(
        inner.x,
        inner.y,
        inner.borderLeftWidth,
        inner.height,
    );

    context.fillStyle = inner.colour;
    context.font = inner.font;
    context.textAlign = "center";
    context.textBaseline = "middle";

    context.fillText(
        inner.text,
        inner.x + inner.width / 2,
        inner.y + inner.height / 2,
    );
}

// Render the current map viewport to a PNG blob.
async function captureMapSnapshot(
    map,
    scaleBarElement = null,
) {
    const size = map.getSize();

    if (
        size === undefined ||
        size[0] <= 0 ||
        size[1] <= 0
    ) {
        throw new Error(
            "The map size is not available for snapshot capture.",
        );
    }

    const scaleBar =
        getScaleBarSnapshot(
            map,
            scaleBarElement,
        );

    const originalTarget = map.getTarget();
    const canvas = document.createElement("canvas");

    canvas.width = size[0];
    canvas.height = size[1];

    const renderComplete = new Promise((resolve) => {
        map.once("rendercomplete", resolve);
    });

    map.setTarget(canvas);

    try {
        await renderComplete;

        drawScaleBar(
            canvas,
            scaleBar,
        );

        const blob = await new Promise(
            (resolve, reject) => {
                canvas.toBlob((result) => {
                    if (result === null) {
                        reject(
                            new Error(
                                "The snapshot could not be encoded as PNG.",
                            ),
                        );
                        return;
                    }

                    resolve(result);
                }, "image/png");
            },
        );

        return blob;
    } finally {
        map.setTarget(originalTarget);
        map.updateSize();
        map.renderSync();
    }
}

// Download a snapshot blob using the supplied filename.
function downloadSnapshot(blob, filename) {
    const url = URL.createObjectURL(blob);
    const downloadLink =
        document.createElement("a");

    downloadLink.href = url;
    downloadLink.download = filename;

    document.body.appendChild(
        downloadLink,
    );

    downloadLink.click();
    downloadLink.remove();

    URL.revokeObjectURL(url);
}

function serializeSnapshotMetadata(metadata) {
    return `${JSON.stringify(
        metadata,
        null,
        4,
    )}\n`;
}

const snapshotPngKeyword = "TIAToolbox.Snapshot.v1";

function pngCrc32(bytes) {
    let crc = 0xffffffff;

    for (const byte of bytes) {
        crc ^= byte;

        for (let bit = 0; bit < 8; bit += 1) {
            const polynomial = (crc & 1) ? 0xedb88320 : 0;
            crc = (crc >>> 1) ^ polynomial;
        }
    }

    return (crc ^ 0xffffffff) >>> 0;
}

function createSnapshotMetadataChunk(metadata) {
    const encoder = new TextEncoder();
    const keyword = encoder.encode(snapshotPngKeyword);
    const json = encoder.encode(serializeSnapshotMetadata(metadata));
    const dataLength = keyword.length + 5 + json.length;

    // A PNG chunk has a 4-byte length, 4-byte type, data, and 4-byte CRC.
    const chunk = new Uint8Array(12 + dataLength);
    const view = new DataView(chunk.buffer);
    view.setUint32(0, dataLength);
    chunk.set(encoder.encode("iTXt"), 4);
    chunk.set(keyword, 8);

    // Five zero bytes terminate the keyword and specify uncompressed text
    // with an empty language tag and translated keyword.
    chunk.set(json, 8 + keyword.length + 5);

    const crcOffset = 8 + dataLength;
    view.setUint32(crcOffset, pngCrc32(chunk.subarray(4, crcOffset)));
    return chunk;
}

// Read viewer-state JSON from the data portion of a PNG iTXt chunk.
function readSnapshotTextChunk(data) {
    const keywordEnd = data.indexOf(0);
    if (keywordEnd < 1 || keywordEnd > 79) {
        throw new Error("Invalid PNG text keyword.");
    }

    const keyword = String.fromCharCode(...data.subarray(0, keywordEnd));
    if (!keyword.startsWith("TIAToolbox.Snapshot.")) {
        return null;
    }
    if (keyword !== snapshotPngKeyword) {
        throw new Error("Unsupported TIAToolbox snapshot version.");
    }

    const compressionFlag = data[keywordEnd + 1];
    if (compressionFlag === 1) {
        throw new Error("Compressed snapshot metadata is unsupported.");
    }
    if (compressionFlag !== 0) {
        throw new Error("Invalid snapshot compression flag.");
    }

    // Skip the compression method, language tag, and translated keyword.
    const languageEnd = data.indexOf(0, keywordEnd + 3);
    const translationEnd = data.indexOf(0, languageEnd + 1);
    if (languageEnd === -1 || translationEnd === -1) {
        throw new Error("Incomplete PNG snapshot metadata.");
    }

    try {
        return new TextDecoder("utf-8", { fatal: true }).decode(
            data.subarray(translationEnd + 1),
        );
    } catch {
        throw new Error("Snapshot metadata contains invalid UTF-8.");
    }
}

// Extract viewer-state JSON from a complete PNG before restoring the viewer.
function readSnapshotPng(bytes) {
    const signature = [137, 80, 78, 71, 13, 10, 26, 10];
    if (!signature.every((byte, index) => bytes[index] === byte)) {
        throw new Error("Invalid PNG signature.");
    }

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let offset = signature.length;
    let json = null;
    let hasImageData = false;

    while (offset + 12 <= bytes.length) {
        const length = view.getUint32(offset);
        const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
        const dataStart = offset + 8;
        const dataEnd = dataStart + length;
        const nextOffset = dataEnd + 4;

        if (nextOffset > bytes.length) {
            throw new Error("Truncated PNG chunk.");
        }
        if (offset === signature.length && (type !== "IHDR" || length !== 13)) {
            throw new Error("Invalid PNG image header.");
        }

        if (type === "iTXt") {
            const checksum = pngCrc32(bytes.subarray(offset + 4, dataEnd));
            if (checksum !== view.getUint32(dataEnd)) {
                throw new Error("Invalid PNG text checksum.");
            }

            const text = readSnapshotTextChunk(bytes.subarray(dataStart, dataEnd));
            if (text !== null) {
                if (json !== null) {
                    throw new Error("PNG contains multiple snapshot entries.");
                }
                json = text;
            }
        }

        if (type === "IDAT") {
            hasImageData = true;
        }
        if (type === "IEND") {
            if (length !== 0 || nextOffset !== bytes.length || !hasImageData) {
                throw new Error("Invalid PNG image structure.");
            }
            if (json === null) {
                throw new Error("PNG contains no TIAToolbox snapshot metadata.");
            }
            return json;
        }

        offset = nextOffset;
    }

    throw new Error("PNG is missing its end chunk.");
}

function bindSnapshotFileInputs(fileInput, dropTarget, loadFile) {
    fileInput.addEventListener("change", () => {
        const file = fileInput.files?.[0];
        fileInput.value = "";

        if (file !== undefined) {
            loadFile(file);
        }
    });

    dropTarget.addEventListener("dragover", (event) => {
        if (event.dataTransfer?.types.includes("Files")) {
            event.preventDefault();
        }
    });

    dropTarget.addEventListener("drop", (event) => {
        const transfer = event.dataTransfer;

        if (!transfer?.types.includes("Files")) {
            return;
        }

        // Keep the browser on the viewer when a file is dropped.
        event.preventDefault();

        if (transfer.files.length !== 1) {
            return;
        }

        const file = transfer.files[0];
        if (file.type === "image/png" || file.name.toLowerCase().endsWith(".png")) {
            loadFile(file);
        }
    });
}

// Read and validate viewer state from a snapshot PNG or legacy JSON file.
async function readSnapshotFile(file) {
    const name = file.name.toLowerCase();
    let json;

    if (name.endsWith(".png") || file.type === "image/png") {
        const bytes = new Uint8Array(await file.arrayBuffer());
        json = readSnapshotPng(bytes);
    } else if (name.endsWith(".json") || file.type === "application/json") {
        json = await file.text();
    } else {
        throw new Error("Choose a snapshot PNG or a legacy JSON file.");
    }

    return parseSnapshotMetadata(json);
}

const snapshotAnnotationDisplayModes =
    new Set([
        "type",
        "property",
        "secondary",
    ]);

const snapshotAnnotationColourMaps =
    new Set([
        "viridis",
        "plasma",
        "inferno",
        "magma",
        "cividis",
        "turbo",
    ]);

function isSnapshotAnnotationType(value) {
    return (
        value === null ||
        typeof value === "string" ||
        typeof value === "boolean" ||
        Number.isFinite(value)
    );
}

function isSnapshotAnnotationColour(colour) {
    return (
        Array.isArray(colour) &&
        colour.length === 4 &&
        colour.every(
            (channel) =>
                Number.isFinite(channel) &&
                channel >= 0 &&
                channel <= 1,
        )
    );
}

// Parse and validate snapshot metadata.
function parseSnapshotMetadata(json) {
    let metadata;

    try {
        metadata = JSON.parse(json);
    } catch {
        throw new Error(
            "Snapshot metadata is not valid JSON.",
        );
    }

    if (
        metadata === null ||
        typeof metadata !== "object" ||
        Array.isArray(metadata)
    ) {
        throw new Error(
            "Snapshot metadata must be a JSON object.",
        );
    }

    if (metadata.version !== 1) {
        throw new Error(
            "Unsupported snapshot metadata version.",
        );
    }

    if (
        metadata.slide === null ||
        typeof metadata.slide !== "object" ||
        typeof metadata.slide.path !== "string" ||
        metadata.slide.path.length === 0
    ) {
        throw new Error(
            "Snapshot metadata does not contain a valid slide path.",
        );
    }

    const viewport = metadata.viewport;

    if (
        viewport === null ||
        typeof viewport !== "object" ||
        !Array.isArray(viewport.centre) ||
        viewport.centre.length !== 2 ||
        !viewport.centre.every(Number.isFinite) ||
        !Number.isFinite(viewport.zoom) ||
        !Number.isFinite(viewport.rotation)
    ) {
        throw new Error(
            "Snapshot metadata does not contain a valid viewport.",
        );
    }

    if (
        !Array.isArray(metadata.overlays) ||
        !metadata.overlays.every((overlay) =>
            overlay !== null &&
            typeof overlay === "object" &&
            typeof overlay.name === "string" &&
            overlay.name.length > 0 &&
            typeof overlay.path === "string" &&
            overlay.path.length > 0 &&
            typeof overlay.visible === "boolean" &&
            Number.isFinite(overlay.opacity) &&
            overlay.opacity >= 0 &&
            overlay.opacity <= 1 &&
            (
                overlay.zIndex === null ||
                Number.isFinite(overlay.zIndex)
            ) &&
            Number.isInteger(overlay.order) &&
            overlay.order >= 0
        )
    ) {
        throw new Error(
            "Snapshot metadata contains an invalid overlay.",
        );
    }

    const scaleBar = metadata.scaleBar;

    if (
        scaleBar === null ||
        typeof scaleBar !== "object" ||
        typeof scaleBar.enabled !== "boolean" ||
        typeof scaleBar.included !== "boolean" ||
        typeof scaleBar.colour !== "string" ||
        !/^#[0-9a-fA-F]{6}$/.test(
            scaleBar.colour,
        ) ||
        !Number.isFinite(scaleBar.opacity) ||
        scaleBar.opacity < 0 ||
        scaleBar.opacity > 100 ||
        !["small", "default", "large"].includes(
            scaleBar.size,
        ) ||
        !["metric", "imperial"].includes(
            scaleBar.units,
        )
    ) {
        throw new Error(
            "Snapshot metadata does not contain valid scale bar settings.",
        );
    }

    const annotations =
        metadata.annotations;

    if (
        annotations === null ||
        typeof annotations !== "object" ||
        Array.isArray(annotations) ||
        !snapshotAnnotationDisplayModes.has(
            annotations.displayMode,
        ) ||
        !snapshotAnnotationColourMaps.has(
            annotations.colourMap,
        ) ||
        !Array.isArray(annotations.layers)
    ) {
        throw new Error(
            "Snapshot metadata does not contain valid annotation settings.",
        );
    }

    if (
        (
            annotations.displayMode === "type" &&
            (
                annotations.property !== null ||
                annotations.secondarySelection !== null
            )
        ) ||
        (
            annotations.displayMode === "property" &&
            (
                typeof annotations.property !== "string" ||
                annotations.property.length === 0 ||
                annotations.secondarySelection !== null
            )
        )
    ) {
        throw new Error(
            "Snapshot metadata does not contain valid annotation settings.",
        );
    }

    const secondarySelection =
        annotations.secondarySelection;

    if (
        annotations.displayMode === "secondary" &&
        (
            typeof annotations.property !== "string" ||
            annotations.property.length === 0 ||
            secondarySelection === null ||
            typeof secondarySelection !== "object" ||
            Array.isArray(secondarySelection) ||
            typeof secondarySelection.layerName !==
                "string" ||
            secondarySelection.layerName.length === 0 ||
            !isSnapshotAnnotationType(
                secondarySelection.annotationType,
            )
        )
    ) {
        throw new Error(
            "Snapshot metadata does not contain valid annotation settings.",
        );
    }

    const overlayNames =
        new Set(
            metadata.overlays.map(
                (overlay) => overlay.name,
            ),
        );

    if (
        !annotations.layers.every(
            (layer) =>
                layer !== null &&
                typeof layer === "object" &&
                !Array.isArray(layer) &&
                typeof layer.name === "string" &&
                layer.name.length > 0 &&
                overlayNames.has(layer.name) &&
                Array.isArray(layer.types) &&
                layer.types.every(
                    (annotation) =>
                        annotation !== null &&
                        typeof annotation ===
                            "object" &&
                        !Array.isArray(
                            annotation,
                        ) &&
                        isSnapshotAnnotationType(
                            annotation.annotationType,
                        ) &&
                        isSnapshotAnnotationColour(
                            annotation.colour,
                        ) &&
                        typeof annotation.visible ===
                            "boolean" &&
                        Number.isFinite(
                            annotation.opacity,
                        ) &&
                        annotation.opacity >= 0 &&
                        annotation.opacity <= 1,
                ),
        )
    ) {
        throw new Error(
            "Snapshot metadata contains invalid annotation layer state.",
        );
    }

    if (
        annotations.displayMode === "secondary" &&
        !annotations.layers.some(
            (layer) =>
                layer.name ===
                    secondarySelection.layerName &&
                layer.types.some(
                    (annotation) =>
                        Object.is(
                            annotation.annotationType,
                            secondarySelection.annotationType,
                        ),
                ),
        )
    ) {
        throw new Error(
            "Snapshot metadata contains an invalid secondary annotation selection.",
        );
    }

    return metadata;
}

function getSnapshotOverlayLayer(
    overlayLayers,
    layerName,
) {
    const layer =
        overlayLayers[layerName];

    if (layer === undefined) {
        throw new Error(
            `Loaded overlay could not be found: ${layerName}`,
        );
    }

    return layer;
}

function validateSnapshotAnnotationRestore(
    metadata,
    annotationLayerNames,
    annotationTypesByLayer,
) {
    const savedLayerNames =
        new Set(
            metadata.layers.map(
                (layer) => layer.name,
            ),
        );

    if (
        savedLayerNames.size !==
            annotationLayerNames.size ||
        [...annotationLayerNames].some(
            (layerName) =>
                !savedLayerNames.has(layerName),
        )
    ) {
        throw new Error(
            "Snapshot annotation state does not match the loaded annotation layers.",
        );
    }

    for (const layer of metadata.layers) {
        const annotationTypes =
            annotationTypesByLayer.get(
                layer.name,
            );

        if (annotationTypes === undefined) {
            throw new Error(
                `Annotation layer is not available: ${layer.name}`,
            );
        }

        const savedTypes =
            layer.types.map(
                (annotation) =>
                    annotation.annotationType,
            );

        if (
            annotationTypes.length !==
                savedTypes.length ||
            annotationTypes.some(
                (annotationType) =>
                    !savedTypes.some(
                        (savedType) =>
                            Object.is(
                                savedType,
                                annotationType,
                            ),
                    ),
            )
        ) {
            throw new Error(
                `Snapshot annotation types do not match layer: ${layer.name}`,
            );
        }
    }
}

// Check every target overlay before changing the slide or its layers.
async function restoreSnapshot(metadata, inspectOverlay, applyState) {
    const { annotations } = metadata;
    const overlayNames = new Set();
    const targetTypesByLayer = new Map();

    for (const { name, path } of metadata.overlays) {
        if (name === "slide" || name !== getFileStem(path) || overlayNames.has(name)) {
            throw new Error(`Invalid snapshot overlay name: ${name}`);
        }
        overlayNames.add(name);

        const types = await inspectOverlay(path, annotations.property);
        if (types !== null) {
            targetTypesByLayer.set(name, types);
        }
    }

    validateSnapshotAnnotationRestore(
        annotations,
        new Set(targetTypesByLayer.keys()),
        targetTypesByLayer,
    );
    if (annotations.property !== null && targetTypesByLayer.size === 0) {
        throw new Error("Snapshot annotation property requires an annotation layer.");
    }

    await applyState(metadata);
}

// Manage snapshot availability and capture.
function createSnapshotController({
    button,
    hasSlide,
    onSnapshot,
}) {
    let loading = false;
    let saving = false;

    function updateButton() {
        const slideLoaded = hasSlide();
        const busy = loading || saving;

        button.disabled =
            busy || !slideLoaded;

        button.innerHTML = busy
            ? '<i class="fas fa-spinner fa-spin"></i>'
            : '<i class="fas fa-camera"></i>';

        button.title = !slideLoaded
            ? "Load a slide to save a snapshot"
            : (
                busy
                    ? "Waiting for viewer to finish"
                    : "Save snapshot"
            );
    }

    function setLoading(value) {
        loading = value;
        updateButton();
    }

    async function saveSnapshot() {
        if (
            loading ||
            saving ||
            !hasSlide()
        ) {
            return;
        }

        saving = true;
        updateButton();

        try {
            await onSnapshot();
        } finally {
            saving = false;
            updateButton();
        }
    }

    button.addEventListener("click", () => {
        saveSnapshot().catch((error) => {
            console.error(
                "Failed to save snapshot.",
                error,
            );
        });
    });

    updateButton();

    return {
        saveSnapshot,
        setLoading,
        updateButton,
    };
}

export {
    bindSnapshotFileInputs,
    captureMapSnapshot,
    createSnapshotMetadataChunk,
    createSnapshotController,
    downloadSnapshot,
    getSnapshotOverlayLayer,
    parseSnapshotMetadata,
    readSnapshotFile,
    readSnapshotPng,
    readSnapshotTextChunk,
    restoreSnapshot,
    validateSnapshotAnnotationRestore,
};

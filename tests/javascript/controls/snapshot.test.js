import {
    afterEach,
    beforeEach,
    describe,
    expect,
    it,
    vi,
} from "vitest";

import { File as NodeFile } from "node:buffer";

import { getSnapshotOverlayTypes } from "../../../tiatoolbox/visualization/openlayers/src/api/tileserver.js";

import {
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
} from "../../../tiatoolbox/visualization/openlayers/src/controls/snapshot.js";

function createMapHarness({
    size = [320, 240],
    targetElement = document.createElement("div"),
} = {}) {
    const originalTarget =
        document.createElement("div");

    let renderComplete = null;

    const map = {
        getSize: vi.fn(() => size),

        getTarget: vi.fn(
            () => originalTarget,
        ),

        getTargetElement: vi.fn(
            () => targetElement,
        ),

        once: vi.fn((event, callback) => {
            if (event === "rendercomplete") {
                renderComplete = callback;
            }
        }),

        setTarget: vi.fn((target) => {
            if (target !== originalTarget) {
                renderComplete?.();
            }
        }),

        updateSize: vi.fn(),
        renderSync: vi.fn(),
    };

    return {
        map,
        originalTarget,
        targetElement,
    };
}

function createScaleBar() {
    const scaleBar =
        document.createElement("div");

    const inner =
        document.createElement("div");

    inner.className =
        "ol-scale-line-inner";

    inner.textContent = "100 µm";

    scaleBar.appendChild(inner);

    scaleBar.style.backgroundColor =
        "rgba(17, 17, 17, 0.8)";

    inner.style.color = "#ffffff";
    inner.style.borderColor = "#ffffff";
    inner.style.borderStyle = "solid";
    inner.style.borderWidth = "1px";
    inner.style.fontSize = "10px";
    inner.style.fontFamily = "sans-serif";
    inner.style.fontWeight = "400";

    scaleBar.getBoundingClientRect =
        vi.fn(() => ({
            left: 20,
            top: 30,
            width: 110,
            height: 25,
        }));

    inner.getBoundingClientRect =
        vi.fn(() => ({
            left: 25,
            top: 35,
            width: 100,
            height: 15,
        }));

    return {
        scaleBar,
        inner,
    };
}

beforeEach(() => {
    Object.defineProperty(
        URL,
        "createObjectURL",
        {
            configurable: true,
            value: vi.fn(
                () => "blob:snapshot",
            ),
        },
    );

    Object.defineProperty(
        URL,
        "revokeObjectURL",
        {
            configurable: true,
            value: vi.fn(),
        },
    );

    vi.spyOn(
        HTMLCanvasElement.prototype,
        "toBlob",
    ).mockImplementation(
        (callback) => {
            callback(
                new Blob(
                    ["snapshot"],
                    {
                        type: "image/png",
                    },
                ),
            );
        },
    );
});

afterEach(() => {
    vi.restoreAllMocks();
});

describe("snapshot capture", () => {
    it("captures the current map size as PNG", async () => {
        const {
            map,
            originalTarget,
        } = createMapHarness();

        const blob =
            await captureMapSnapshot(map);

        expect(blob).toBeInstanceOf(Blob);
        expect(blob.type).toBe("image/png");

        const snapshotCanvas =
            map.setTarget.mock.calls[0][0];

        expect(snapshotCanvas.width).toBe(320);
        expect(snapshotCanvas.height).toBe(240);

        expect(
            map.setTarget,
        ).toHaveBeenLastCalledWith(
            originalTarget,
        );

        expect(
            map.updateSize,
        ).toHaveBeenCalledOnce();

        expect(
            map.renderSync,
        ).toHaveBeenCalledOnce();
    });

    it("rejects capture when the map size is unavailable", async () => {
        const {
            map,
        } = createMapHarness();

        map.getSize.mockReturnValue(
            undefined,
        );

        await expect(
            captureMapSnapshot(map),
        ).rejects.toThrow(
            "The map size is not available for snapshot capture.",
        );
    });

    it("rejects capture when the map width is zero", async () => {
        const {
            map,
        } = createMapHarness({
            size: [0, 240],
        });

        await expect(
            captureMapSnapshot(map),
        ).rejects.toThrow(
            "The map size is not available for snapshot capture.",
        );
    });

    it("rejects capture when the map height is zero", async () => {
        const {
            map,
        } = createMapHarness({
            size: [320, 0],
        });

        await expect(
            captureMapSnapshot(map),
        ).rejects.toThrow(
            "The map size is not available for snapshot capture.",
        );
    });

    it("restores the map when PNG encoding fails", async () => {
        vi.spyOn(
            HTMLCanvasElement.prototype,
            "toBlob",
        ).mockImplementation(
            (callback) => {
                callback(null);
            },
        );

        const {
            map,
            originalTarget,
        } = createMapHarness();

        await expect(
            captureMapSnapshot(map),
        ).rejects.toThrow(
            "The snapshot could not be encoded as PNG.",
        );

        expect(
            map.setTarget,
        ).toHaveBeenLastCalledWith(
            originalTarget,
        );

        expect(
            map.updateSize,
        ).toHaveBeenCalledOnce();

        expect(
            map.renderSync,
        ).toHaveBeenCalledOnce();
    });

    it("draws a visible scale bar onto the snapshot", async () => {
        const targetElement =
            document.createElement("div");

        targetElement.getBoundingClientRect =
            vi.fn(() => ({
                left: 10,
                top: 20,
                width: 320,
                height: 240,
            }));

        const {
            scaleBar,
        } = createScaleBar();

        const context = {
            fillStyle: "",
            font: "",
            textAlign: "",
            textBaseline: "",
            fillRect: vi.fn(),
            fillText: vi.fn(),
        };

        vi.spyOn(
            HTMLCanvasElement.prototype,
            "getContext",
        ).mockReturnValue(context);

        const {
            map,
        } = createMapHarness({
            targetElement,
        });

        await captureMapSnapshot(
            map,
            scaleBar,
        );

        expect(
            context.fillRect,
        ).toHaveBeenCalled();

        expect(
            context.fillText,
        ).toHaveBeenCalledWith(
            "100 µm",
            65,
            22.5,
        );
    });

    it("does not draw a hidden scale bar", async () => {
        const {
            scaleBar,
        } = createScaleBar();

        scaleBar.classList.add(
            "viewer-control-hidden",
        );

        const getContext =
            vi.spyOn(
                HTMLCanvasElement.prototype,
                "getContext",
            );

        const {
            map,
        } = createMapHarness();

        await captureMapSnapshot(
            map,
            scaleBar,
        );

        expect(
            getContext,
        ).not.toHaveBeenCalled();
    });

    it("ignores a scale bar without an inner element", async () => {
        const scaleBar =
            document.createElement("div");

        const getContext =
            vi.spyOn(
                HTMLCanvasElement.prototype,
                "getContext",
            );

        const {
            map,
        } = createMapHarness();

        await captureMapSnapshot(
            map,
            scaleBar,
        );

        expect(
            getContext,
        ).not.toHaveBeenCalled();
    });

    it("continues when the canvas context is unavailable", async () => {
        const {
            scaleBar,
        } = createScaleBar();

        vi.spyOn(
            HTMLCanvasElement.prototype,
            "getContext",
        ).mockReturnValue(null);

        const {
            map,
        } = createMapHarness();

        await expect(
            captureMapSnapshot(
                map,
                scaleBar,
            ),
        ).resolves.toBeInstanceOf(Blob);
    });
});

describe("snapshot metadata parsing", () => {
    it("parses supported snapshot metadata", () => {
        const expected = {
            version: 1,
            slide: {
                path: "slides/example.svs",
            },
            viewport: {
                centre: [120, -80],
                zoom: 4,
                rotation: 0.5,
            },
            overlays: [
                {
                    name: "example_overlay",
                    path: "overlays/example_overlay.db",
                    visible: true,
                    opacity: 0.75,
                    zIndex: 1,
                    order: 1,
                },
            ],
            annotations: {
                displayMode: "type",
                property: null,
                secondarySelection: null,
                colourMap: "viridis",
                layers: [
                    {
                        name: "example_overlay",
                        types: [
                            {
                                annotationType: "Example",
                                colour: [
                                    0.2,
                                    0.4,
                                    0.6,
                                    1,
                                ],
                                visible: true,
                                opacity: 1,
                            },
                        ],
                    },
                ],
            },
            scaleBar: {
                enabled: true,
                included: true,
                colour: "#ffffff",
                opacity: 80,
                size: "default",
                units: "metric",
            },
        };

        const metadata =
            parseSnapshotMetadata(
                JSON.stringify(expected),
            );

        expect(metadata).toEqual(expected);
    });

    it("parses supported secondary annotation metadata", () => {
        const metadata = {
            version: 1,
            slide: {
                path: "slides/example.svs",
            },
            viewport: {
                centre: [120, -80],
                zoom: 4,
                rotation: 0.5,
            },
            overlays: [
                {
                    name: "example_overlay",
                    path: "overlays/example_overlay.db",
                    visible: true,
                    opacity: 0.75,
                    zIndex: 1,
                    order: 1,
                },
            ],
            annotations: {
                displayMode: "secondary",
                property: "prob",
                secondarySelection: {
                    layerName: "example_overlay",
                    annotationType: "Example",
                },
                colourMap: "magma",
                layers: [
                    {
                        name: "example_overlay",
                        types: [
                            {
                                annotationType: "Example",
                                colour: [
                                    0.2,
                                    0.4,
                                    0.6,
                                    1,
                                ],
                                visible: true,
                                opacity: 0.8,
                            },
                        ],
                    },
                ],
            },
            scaleBar: {
                enabled: true,
                included: true,
                colour: "#ffffff",
                opacity: 80,
                size: "default",
                units: "metric",
            },
        };

        expect(
            parseSnapshotMetadata(
                JSON.stringify(metadata),
            ),
        ).toEqual(metadata);
    });

    it("rejects an invalid annotation display mode", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [],
                        annotations: {
                            displayMode: "invalid",
                            property: null,
                            secondarySelection: null,
                            colourMap: "viridis",
                            layers: [],
                        },
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "default",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain valid annotation settings.",
        );
    });

    it("rejects invalid property annotation settings", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [],
                        annotations: {
                            displayMode: "property",
                            property: null,
                            secondarySelection: null,
                            colourMap: "viridis",
                            layers: [],
                        },
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "default",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain valid annotation settings.",
        );
    });

    it("rejects invalid secondary annotation settings", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [],
                        annotations: {
                            displayMode: "secondary",
                            property: "prob",
                            secondarySelection: null,
                            colourMap: "viridis",
                            layers: [],
                        },
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "default",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain valid annotation settings.",
        );
    });

    it("rejects invalid annotation layer state", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [
                            {
                                name: "example_overlay",
                                path: "overlays/example_overlay.db",
                                visible: true,
                                opacity: 0.75,
                                zIndex: 1,
                                order: 1,
                            },
                        ],
                        annotations: {
                            displayMode: "type",
                            property: null,
                            secondarySelection: null,
                            colourMap: "viridis",
                            layers: [
                                {
                                    name: "example_overlay",
                                    types: [
                                        {
                                            annotationType: "Example",
                                            colour: [
                                                0.2,
                                                0.4,
                                                0.6,
                                                2,
                                            ],
                                            visible: true,
                                            opacity: 1,
                                        },
                                    ],
                                },
                            ],
                        },
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "default",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata contains invalid annotation layer state.",
        );
    });

    it("rejects an invalid secondary annotation selection", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [
                            {
                                name: "example_overlay",
                                path: "overlays/example_overlay.db",
                                visible: true,
                                opacity: 0.75,
                                zIndex: 1,
                                order: 1,
                            },
                        ],
                        annotations: {
                            displayMode: "secondary",
                            property: "prob",
                            secondarySelection: {
                                layerName: "example_overlay",
                                annotationType: "Missing",
                            },
                            colourMap: "magma",
                            layers: [
                                {
                                    name: "example_overlay",
                                    types: [
                                        {
                                            annotationType: "Example",
                                            colour: [
                                                0.2,
                                                0.4,
                                                0.6,
                                                1,
                                            ],
                                            visible: true,
                                            opacity: 1,
                                        },
                                    ],
                                },
                            ],
                        },
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "default",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata contains an invalid secondary annotation selection.",
        );
    });

    it("rejects an invalid slide path", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain a valid slide path.",
        );
    });

    it("rejects an invalid viewport", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120],
                            zoom: 4,
                            rotation: 0,
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain a valid viewport.",
        );
    });

    it("rejects an invalid overlay", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [
                            {
                                name: "example_overlay",
                                path: "",
                                visible: true,
                                opacity: 0.75,
                                zIndex: 1,
                                order: 1,
                            },
                        ],
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "default",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata contains an invalid overlay.",
        );
    });

    it("rejects invalid scale bar settings", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [],
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "default",
                            units: "invalid",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain valid scale bar settings.",
        );
    });

    it("rejects an invalid scale bar colour", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [],
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "invalid",
                            opacity: 80,
                            size: "default",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain valid scale bar settings.",
        );
    });

    it("rejects an unsupported scale bar size", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 1,
                        slide: {
                            path: "slides/example.svs",
                        },
                        viewport: {
                            centre: [120, -80],
                            zoom: 4,
                            rotation: 0,
                        },
                        overlays: [],
                        scaleBar: {
                            enabled: true,
                            included: true,
                            colour: "#ffffff",
                            opacity: 80,
                            size: "invalid",
                            units: "metric",
                        },
                    }),
                ),
        ).toThrow(
            "Snapshot metadata does not contain valid scale bar settings.",
        );
    });

    it("rejects invalid JSON", () => {
        expect(
            () => parseSnapshotMetadata("{"),
        ).toThrow(
            "Snapshot metadata is not valid JSON.",
        );
    });

    it("rejects non-object metadata", () => {
        for (const json of [
            "null",
            "[]",
            '"snapshot"',
        ]) {
            expect(
                () => parseSnapshotMetadata(json),
            ).toThrow(
                "Snapshot metadata must be a JSON object.",
            );
        }
    });

    it("rejects unsupported versions", () => {
        expect(
            () =>
                parseSnapshotMetadata(
                    JSON.stringify({
                        version: 2,
                    }),
                ),
        ).toThrow(
            "Unsupported snapshot metadata version.",
        );
    });
});

describe("snapshot metadata restore validation", () => {
    const metadata = {
        layers: [
            {
                name: "example_overlay",
                types: [
                    {
                        annotationType: "Example",
                    },
                ],
            },
        ],
    };

    it.each(["property", "secondary"])(
        "checks the %s property on every overlay before applying the snapshot",
        async (displayMode) => {
            const names = ["first", "second"];
            const snapshot = {
                overlays: names.map((name) => ({ name, path: `overlays/${name}.db` })),
                annotations: {
                    displayMode,
                    property: "area",
                    secondarySelection: displayMode === "secondary"
                        ? { layerName: "first", annotationType: "Example" }
                        : null,
                    layers: names.map((name) => ({ ...metadata.layers[0], name })),
                },
            };
            vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, { body }) => {
                if (
                    body.get("overlay_path") === "overlays/second.db" &&
                    body.get("property") === "area"
                ) {
                    return new Response("Unavailable snapshot annotation property.", {
                        status: 422,
                    });
                }
                return Response.json(["Example"]);
            });
            const applyState = vi.fn();

            await expect(restoreSnapshot(snapshot, getSnapshotOverlayTypes, applyState))
                .rejects.toThrow("Unavailable snapshot annotation property. (overlays/second.db)");
            expect(applyState).not.toHaveBeenCalled();

            snapshot.annotations.property = "diameter";
            await restoreSnapshot(snapshot, getSnapshotOverlayTypes, applyState);
            expect(applyState).toHaveBeenCalledExactlyOnceWith(snapshot);
        },
    );

    it("rejects property mode without an annotation layer before applying the snapshot", async () => {
        const snapshot = { overlays: [], annotations: { property: "area", layers: [] } };
        const applyState = vi.fn();
        await expect(restoreSnapshot(snapshot, vi.fn(), applyState))
            .rejects.toThrow("requires an annotation layer");
        expect(applyState).not.toHaveBeenCalled();
    });

    it("rejects an overlay with a mismatched name before changing the view", async () => {
        const snapshot = {
            annotations: metadata,
            overlays: [{ name: "other", path: "overlays/example_overlay.db" }],
        };
        const inspectOverlay = vi.fn();
        const applyState = vi.fn();
        await expect(restoreSnapshot(snapshot, inspectOverlay, applyState))
            .rejects.toThrow("Invalid snapshot overlay name: other");
        expect(inspectOverlay).not.toHaveBeenCalled();
        expect(applyState).not.toHaveBeenCalled();
    });

    it("returns a loaded snapshot overlay layer", () => {
        const layer = {};

        expect(
            getSnapshotOverlayLayer(
                {
                    example_overlay: layer,
                },
                "example_overlay",
            ),
        ).toBe(layer);
    });

    it("rejects a missing snapshot overlay layer", () => {
        expect(
            () =>
                getSnapshotOverlayLayer(
                    {},
                    "example_overlay",
                ),
        ).toThrow(
            "Loaded overlay could not be found: example_overlay",
        );
    });

    it("accepts matching annotation restore state", () => {
        expect(
            () =>
                validateSnapshotAnnotationRestore(
                    metadata,
                    new Set([
                        "example_overlay",
                    ]),
                    new Map([
                        [
                            "example_overlay",
                            ["Example"],
                        ],
                    ]),
                ),
        ).not.toThrow();
    });

    it("rejects mismatched annotation layers", () => {
        expect(
            () =>
                validateSnapshotAnnotationRestore(
                    metadata,
                    new Set(),
                    new Map(),
                ),
        ).toThrow(
            "Snapshot annotation state does not match the loaded annotation layers.",
        );
    });

    it("rejects an unavailable annotation layer", () => {
        expect(
            () =>
                validateSnapshotAnnotationRestore(
                    metadata,
                    new Set([
                        "example_overlay",
                    ]),
                    new Map(),
                ),
        ).toThrow(
            "Annotation layer is not available: example_overlay",
        );
    });

    it("rejects mismatched annotation types", () => {
        expect(
            () =>
                validateSnapshotAnnotationRestore(
                    metadata,
                    new Set([
                        "example_overlay",
                    ]),
                    new Map([
                        [
                            "example_overlay",
                            ["Other"],
                        ],
                    ]),
                ),
        ).toThrow(
            "Snapshot annotation types do not match layer: example_overlay",
        );
    });
});

describe("snapshot file inputs", () => {
    let picker;
    let target;
    let loadFile;

    const png = new File([], "snapshot.PNG");
    const json = new File([], "legacy.json", { type: "application/json" });

    beforeEach(() => {
        picker = document.createElement("input");
        picker.type = "file";
        target = document.createElement("div");
        loadFile = vi.fn();
        bindSnapshotFileInputs(picker, target, loadFile);
    });

    function sendDrag(type, types, files = []) {
        const event = new Event(type, { cancelable: true });
        Object.defineProperty(event, "dataTransfer", {
            value: { types, files },
        });
        target.dispatchEvent(event);
        return event;
    }

    it("forwards a legacy JSON selected through the picker", () => {
        Object.defineProperty(picker, "files", { value: [json] });
        picker.dispatchEvent(new Event("change"));

        expect(loadFile).toHaveBeenCalledTimes(1);
        expect(loadFile.mock.calls[0][0]).toBe(json);
    });

    it("accepts one dropped PNG even when its MIME type is empty", () => {
        expect(sendDrag("dragover", ["Files"]).defaultPrevented).toBe(true);
        expect(sendDrag("drop", ["Files"], [png]).defaultPrevented).toBe(true);

        expect(loadFile).toHaveBeenCalledTimes(1);
        expect(loadFile.mock.calls[0][0]).toBe(png);
    });

    it("ignores JSON and multi-file drops and leaves text drags alone", () => {
        sendDrag("drop", ["Files"], [json]);
        sendDrag("drop", ["Files"], [png, png]);

        expect(sendDrag("dragover", ["text/plain"]).defaultPrevented).toBe(false);
        expect(sendDrag("drop", ["text/plain"]).defaultPrevented).toBe(false);
        expect(loadFile).not.toHaveBeenCalled();
    });
});

describe("snapshot PNG reader", () => {
    // A complete 1 × 1 PNG without metadata.
    const plainPng = Uint8Array.from(
        atob(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC" +
            "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        ),
        (character) => character.charCodeAt(0),
    );

    function withTextChunk(chunk) {
        return Uint8Array.from([
            ...plainPng.subarray(0, -12),
            ...chunk,
            ...plainPng.subarray(-12),
        ]);
    }

    it("loads the same viewer state from a PNG and a legacy JSON file", async () => {
        const state = {
            version: 1,
            slide: { path: "slides/example.svs" },
            viewport: { centre: [120, -80], zoom: 4, rotation: 0.5 },
            overlays: [],
            annotations: {
                displayMode: "type", property: null, secondarySelection: null,
                colourMap: "viridis", layers: [],
            },
            scaleBar: {
                enabled: true, included: true, colour: "#ffffff",
                opacity: 80, size: "default", units: "metric",
            },
        };
        const png = withTextChunk(createSnapshotMetadataChunk(state));
        const json = JSON.stringify(state);

        for (const file of [
            new NodeFile([png], "view.PNG"),
            new NodeFile([png], "view", { type: "image/png" }),
            new NodeFile([json], "view.JSON"),
            new NodeFile([json], "view", { type: "application/json" }),
        ]) {
            await expect(readSnapshotFile(file)).resolves.toEqual(state);
        }
        await expect(readSnapshotFile(new NodeFile(["notes"], "notes.txt")))
            .rejects.toThrow("Choose a snapshot PNG or a legacy JSON file.");
    });

    it("rejects two snapshot entries in one PNG", () => {
        const chunk = createSnapshotMetadataChunk({ version: 1 });
        expect(() => readSnapshotPng(withTextChunk([...chunk, ...chunk])))
            .toThrow("PNG contains multiple snapshot entries.");
    });

    // This fixture starts with an 8-byte signature and a 25-byte IHDR chunk.
    const signature = plainPng.subarray(0, 8);
    const headerEnd = 33;
    it.each([
        ["bad signature", plainPng.subarray(1), "Invalid PNG signature."],
        ["truncated header chunk", plainPng.subarray(0, 20), "Truncated PNG chunk."],
        ["missing header", Uint8Array.of(...signature, ...plainPng.subarray(headerEnd)), "Invalid PNG image header."],
        ["missing image data", Uint8Array.of(...plainPng.subarray(0, headerEnd), ...plainPng.subarray(-12)), "Invalid PNG image structure."],
        ["missing end chunk", plainPng.subarray(0, -12), "PNG is missing its end chunk."],
    ])("rejects a PNG with %s", (_name, bytes, message) => {
        expect(() => readSnapshotPng(bytes)).toThrow(message);
    });

    it("reads viewer state from a complete PNG", () => {
        const metadata = { slide: "café.svs" };
        const png = withTextChunk(createSnapshotMetadataChunk(metadata));

        expect(JSON.parse(readSnapshotPng(png))).toEqual(metadata);
    });

    it("explains when a PNG has no snapshot metadata", () => {
        expect(() => readSnapshotPng(plainPng)).toThrow(
            "PNG contains no TIAToolbox snapshot metadata.",
        );
    });

    it("rejects a damaged metadata checksum", () => {
        const chunk = createSnapshotMetadataChunk({ slide: "café.svs" });
        chunk[chunk.length - 1] ^= 1;
        const png = withTextChunk(chunk);

        expect(() => readSnapshotPng(png)).toThrow(
            "Invalid PNG text checksum.",
        );
    });
});

describe("snapshot downloads", () => {
    it("writes UTF-8 snapshot metadata in a valid PNG iTXt chunk", () => {
        const chunk = createSnapshotMetadataChunk({ slide: "café.svs" });
        const view = new DataView(chunk.buffer);
        const text = new TextDecoder("utf-8", { fatal: true });

        expect(view.getUint32(0)).toBe(56);
        expect(chunk.length).toBe(68);
        expect(text.decode(chunk.subarray(4, -4))).toBe(
            "iTXtTIAToolbox.Snapshot.v1\0\0\0\0\0" +
            '{\n    "slide": "café.svs"\n}\n',
        );
        expect(view.getUint32(chunk.length - 4)).toBe(0x67c1994c);
    });

    it.each([
        ["Invalid PNG text keyword.", ""],
        ["Unsupported TIAToolbox snapshot version.", "TIAToolbox.Snapshot.v2\0"],
        ["Compressed snapshot metadata is unsupported.", "TIAToolbox.Snapshot.v1\0\x01"],
        ["Invalid snapshot compression flag.", "TIAToolbox.Snapshot.v1\0\x02"],
        ["Incomplete PNG snapshot metadata.", "TIAToolbox.Snapshot.v1\0\0\0en"],
    ])("rejects invalid snapshot text with message %s", (message, input) => {
        expect(() => readSnapshotTextChunk(new TextEncoder().encode(input))).toThrow(message);
    });

    it("reads UTF-8 viewer state from a snapshot text chunk", () => {
        const metadata = { slide: "café.svs" };
        const chunk = createSnapshotMetadataChunk(metadata);

        // Skip the length and type at the start and the CRC at the end.
        const json = readSnapshotTextChunk(chunk.subarray(8, -4));

        expect(JSON.parse(json)).toEqual(metadata);
    });

    it("skips unrelated PNG text", () => {
        const data = new TextEncoder().encode(
            "Description\0\0\0\0\0Slide preview",
        );

        expect(readSnapshotTextChunk(data)).toBeNull();
    });

    it("rejects invalid UTF-8 in snapshot text", () => {
        const chunk = createSnapshotMetadataChunk({ slide: "café.svs" });
        const data = chunk.subarray(8, -4);
        data[data.length - 1] = 0xff;

        expect(() => readSnapshotTextChunk(data)).toThrow(
            "Snapshot metadata contains invalid UTF-8.",
        );
    });

    it("downloads a snapshot using the supplied filename", () => {
        let clickedLink = null;

        vi.spyOn(
            HTMLAnchorElement.prototype,
            "click",
        ).mockImplementation(
            function click() {
                clickedLink = this;
            },
        );

        const blob =
            new Blob(
                ["snapshot"],
                {
                    type: "image/png",
                },
            );

        downloadSnapshot(
            blob,
            "slide_snapshot.png",
        );

        expect(
            URL.createObjectURL,
        ).toHaveBeenCalledWith(blob);

        expect(clickedLink.download).toBe(
            "slide_snapshot.png",
        );

        expect(clickedLink.href).toBe(
            "blob:snapshot",
        );

        expect(
            URL.revokeObjectURL,
        ).toHaveBeenCalledWith(
            "blob:snapshot",
        );
    });
});

describe("snapshot controller", () => {
    it("disables capture when no slide is loaded", async () => {
        const button =
            document.createElement("button");

        const onSnapshot = vi.fn();

        const controller =
            createSnapshotController({
                button,
                hasSlide: () => false,
                onSnapshot,
            });

        expect(button.disabled).toBe(true);

        expect(button.title).toBe(
            "Load a slide to save a snapshot",
        );

        await controller.saveSnapshot();

        expect(
            onSnapshot,
        ).not.toHaveBeenCalled();
    });

    it("disables capture while loading", async () => {
        const button =
            document.createElement("button");

        const onSnapshot = vi.fn();

        const controller =
            createSnapshotController({
                button,
                hasSlide: () => true,
                onSnapshot,
            });

        controller.setLoading(true);

        expect(button.disabled).toBe(true);

        expect(button.title).toBe(
            "Waiting for viewer to finish",
        );

        expect(button.innerHTML).toContain(
            "fa-spinner",
        );

        await controller.saveSnapshot();

        expect(
            onSnapshot,
        ).not.toHaveBeenCalled();
    });

    it("captures a snapshot when available", async () => {
        const button =
            document.createElement("button");

        const onSnapshot =
            vi.fn().mockResolvedValue();

        const controller =
            createSnapshotController({
                button,
                hasSlide: () => true,
                onSnapshot,
            });

        expect(button.disabled).toBe(false);

        await controller.saveSnapshot();

        expect(
            onSnapshot,
        ).toHaveBeenCalledOnce();

        expect(button.disabled).toBe(false);

        expect(button.title).toBe(
            "Save snapshot",
        );

        expect(button.innerHTML).toContain(
            "fa-camera",
        );
    });

    it("prevents another capture while saving", async () => {
        const button =
            document.createElement("button");

        let finishSnapshot;

        const onSnapshot =
            vi.fn(
                () =>
                    new Promise((resolve) => {
                        finishSnapshot =
                            resolve;
                    }),
            );

        const controller =
            createSnapshotController({
                button,
                hasSlide: () => true,
                onSnapshot,
            });

        const firstSnapshot =
            controller.saveSnapshot();

        expect(button.disabled).toBe(true);

        await controller.saveSnapshot();

        expect(
            onSnapshot,
        ).toHaveBeenCalledOnce();

        finishSnapshot();

        await firstSnapshot;

        expect(button.disabled).toBe(false);
    });

    it("restores the button when capture fails", async () => {
        const button =
            document.createElement("button");

        const controller =
            createSnapshotController({
                button,
                hasSlide: () => true,
                onSnapshot: vi
                    .fn()
                    .mockRejectedValue(
                        new Error(
                            "Capture failed",
                        ),
                    ),
            });

        await expect(
            controller.saveSnapshot(),
        ).rejects.toThrow(
            "Capture failed",
        );

        expect(button.disabled).toBe(false);

        expect(button.title).toBe(
            "Save snapshot",
        );
    });

    it("logs failed captures started from the button", async () => {
        const button =
            document.createElement("button");

        const error =
            new Error("Capture failed");

        const consoleError =
            vi.spyOn(
                console,
                "error",
            ).mockImplementation(
                () => {},
            );

        createSnapshotController({
            button,
            hasSlide: () => true,
            onSnapshot: vi
                .fn()
                .mockRejectedValue(error),
        });

        button.click();

        await vi.waitFor(() => {
            expect(
                consoleError,
            ).toHaveBeenCalledWith(
                "Failed to save snapshot.",
                error,
            );
        });
    });
});

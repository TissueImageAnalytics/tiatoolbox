import { createFileSelect } from "../components/file-select.js";
import { getFileStem } from "../utils/paths.js";


// Manage slide and overlay selection, panel state and loading actions.
function createFilesPanelController({
    panel,
    toggle,
    container,
    configuredSlides,
    configuredOverlays,
    getCurrentSlidePath,
    hasSlide,
    hasOverlays,
    onSlideSelected,
    onOverlaySelected,
    onClearSlide,
    onClearOverlays,
    onToggleComparison,
    onOverlayPaneSelected,
    onOpen,
}) {
    const fileSelectors =
        document.createElement("div");

    fileSelectors.className =
        "viewer-file-selectors";

    const slideSelect =
        createFileSelect("Select slide");

    const overlaySelect =
        createFileSelect("Load overlay");

    const paneLabel = document.createElement("label");
    paneLabel.className = "overlay-pane-selector";
    paneLabel.hidden = true;
    paneLabel.append("Load overlay on ");
    const paneSelect = document.createElement("select");
    for (const [value, label] of [["left", "Left"], ["right", "Right"]]) {
        paneSelect.add(new Option(label, value));
    }
    paneSelect.addEventListener("change", () => onOverlayPaneSelected(paneSelect.value));
    paneLabel.append(paneSelect);

    fileSelectors.append(
        slideSelect,
        paneLabel,
        overlaySelect,
    );

    const fileActions =
        document.createElement("div");

    fileActions.className =
        "viewer-file-actions";

    function createFileActionButton(label) {
        const button =
            document.createElement("button");

        button.type = "button";
        button.textContent = label;

        return button;
    }

    const clearSlideButton =
        createFileActionButton("Clear Slide");

    const clearOverlaysButton =
        createFileActionButton("Clear Overlays");

    clearSlideButton.disabled = true;
    clearOverlaysButton.disabled = true;

    const compareButton = createFileActionButton("Compare current slide");
    compareButton.addEventListener("click", onToggleComparison);

    fileActions.append(
        clearSlideButton,
        clearOverlaysButton,
        compareButton,
    );
    container.append(
        fileSelectors,
        fileActions,
    );

    const snapshotLoadButton =
        document.getElementById(
            "settings-snapshot-load",
        );

    if (snapshotLoadButton !== null) {
        const snapshotSection =
            document.createElement("div");

        snapshotSection.className =
            "viewer-file-snapshot-section";

        const snapshotActions =
            document.createElement("div");

        snapshotActions.className =
            "viewer-file-actions viewer-file-snapshot-actions";

        snapshotActions.append(snapshotLoadButton);
        snapshotSection.append(snapshotActions);
        container.append(snapshotSection);
    }

    function setOpen(open) {
        if (open) {
            onOpen();
        }

        panel.classList.toggle(
            "hidden",
            !open,
        );

        toggle.classList.toggle(
            "active",
            open,
        );

        toggle.innerHTML = open
            ? '<i class="fas fa-folder-open"></i>'
            : '<i class="fas fa-folder"></i>';

        if (!open) {
            for (
                const select of
                    panel.querySelectorAll(
                        ".viewer-file-select.open",
                    )
            ) {
                select.close?.();
            }
        }
    }

    function populateFileSelect(
        select,
        files,
        placeholder,
    ) {
        select.setFiles(
            files,
            placeholder,
        );
    }

    function getMatchingOverlays(slidePath) {
        if (!paneLabel.hidden) {
            return configuredOverlays.files.filter(
                (file) => !/\.(mha|npy|json)$/i.test(file.name),
            );
        }

        const slideStem =
            getFileStem(slidePath);

        return configuredOverlays.files.filter(
            (file) => {
                const fileName =
                    file.name
                        .split(/[\\/]/)
                        .pop() ?? file.name;

                return fileName.includes(
                    slideStem,
                );
            },
        );
    }

    function updateOverlaySelect() {
        if (
            configuredOverlays.directory === null
        ) {
            populateFileSelect(
                overlaySelect,
                [],
                "No overlay directory configured",
            );

            return;
        }

        const currentSlidePath =
            getCurrentSlidePath();

        if (currentSlidePath === null) {
            populateFileSelect(
                overlaySelect,
                [],
                "Select slide first",
            );

            return;
        }

        const matchingOverlays =
            getMatchingOverlays(
                currentSlidePath,
            );

        populateFileSelect(
            overlaySelect,
            matchingOverlays,
            matchingOverlays.length === 0
                ? "No matching overlays"
                : "Load overlay",
        );
    }

    function setSlide(filePath) {
        slideSelect.value = filePath;
    }

    let loading = false;

    function updateActionState() {
        const slideLoaded = hasSlide();

        compareButton.disabled = loading || !slideLoaded;
        paneSelect.disabled = loading || !slideLoaded;

        const overlaysLoaded =
            hasOverlays();

        const currentSlidePath =
            getCurrentSlidePath();

        const hasMatchingOverlays =
            currentSlidePath !== null &&
            getMatchingOverlays(
                currentSlidePath,
            ).length > 0;

        clearSlideButton.disabled =
            loading || !slideLoaded;

        clearOverlaysButton.disabled =
            loading || !slideLoaded ||
            !overlaysLoaded;

        slideSelect.disabled =
            loading || configuredSlides.files.length === 0;

        overlaySelect.disabled =
            loading || !slideLoaded ||
            !hasMatchingOverlays;
    }

    function setBusy(busy) {
        loading = busy;
        updateActionState();
    }

    slideSelect.addEventListener(
        "change",
        async (event) => {
            const filePath =
                event.detail ??
                slideSelect.value;

            if (filePath === "") {
                return;
            }

            setBusy(true);

            try {
                await onSlideSelected(
                    filePath,
                );

                overlaySelect.value = "";
            } catch (error) {
                console.error(error);
            } finally {
                setBusy(false);
            }
        },
    );

    overlaySelect.addEventListener(
        "change",
        async (event) => {
            const filePath =
                event.detail ??
                overlaySelect.value;

            if (filePath === "") {
                return;
            }

            setBusy(true);

            try {
                await onOverlaySelected(
                    filePath,
                );

                overlaySelect.value = "";
            } catch (error) {
                console.error(error);
            } finally {
                setBusy(false);
            }
        },
    );

    clearSlideButton.addEventListener(
        "click",
        async () => {
            setBusy(true);

            try {
                await onClearSlide();

                slideSelect.value = "";
                overlaySelect.value = "";

                updateOverlaySelect();
            } catch (error) {
                console.error(error);
            } finally {
                setBusy(false);
            }
        },
    );

    clearOverlaysButton.addEventListener(
        "click",
        async () => {
            setBusy(true);

            try {
                await onClearOverlays();

                overlaySelect.value = "";
            } catch (error) {
                console.error(error);
            } finally {
                setBusy(false);
            }
        },
    );

    toggle.addEventListener(
        "click",
        () => {
            const open =
                panel.classList.contains(
                    "hidden",
                );

            setOpen(open);
        },
    );

    populateFileSelect(
        slideSelect,
        configuredSlides.files,
        configuredSlides.directory === null
            ? "No slide directory configured"
            : "Select slide",
    );

    updateOverlaySelect();
    updateActionState();

    return {
        setOverlayPane(pane) {
            paneSelect.value = pane;
        },

        setComparisonOpen(open, sameSlide = false) {
            paneLabel.hidden = !sameSlide;
            updateOverlaySelect();
            updateActionState();
            compareButton.textContent = open
                ? "Close comparison"
                : "Compare current slide";
        },

        setOpen,
        setSlide,
        updateActionState,
        updateOverlaySelect,
    };
}

export { createFilesPanelController };

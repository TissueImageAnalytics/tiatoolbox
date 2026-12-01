"""Simple Flask WSGI apps to display tiles as slippery maps."""

from __future__ import annotations

import copy
import io
import json
import os
import secrets
import sys
import tempfile
import urllib
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np
from flask import Flask, Response, jsonify, make_response, request, send_file
from flask.templating import render_template
from matplotlib import colormaps
from openslide import OpenSlideError
from PIL import Image
from shapely.geometry import Point, mapping

from tiatoolbox import data, logger
from tiatoolbox.annotation import AnnotationStore, SQLiteStore
from tiatoolbox.tools.pyramid import AnnotationTileGenerator, ZoomifyGenerator
from tiatoolbox.tools.registration.wsi_registration import AffineWSITransformer
from tiatoolbox.utils.exceptions import FileNotSupportedError
from tiatoolbox.utils.misc import store_from_dat
from tiatoolbox.utils.postproc_defs import MultichannelToRGB
from tiatoolbox.utils.visualization import AnnotationRenderer, colourise_image
from tiatoolbox.wsicore.wsireader import (
    OpenSlideWSIReader,
    TransformedWSIReader,
    VirtualWSIReader,
    WSIReader,
    is_dicom,
    is_ngff,
)

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.colors import Colormap

    from tiatoolbox.annotation.storage import Annotation
    from tiatoolbox.type_hints import IntPair, Resolution, Units
    from tiatoolbox.wsicore import WSIMeta


class _AffineComparisonReader(WSIReader):
    """Read affine comparison tiles on the fixed slide's grid."""

    def __init__(
        self: _AffineComparisonReader,
        moving_path: str | Path,
        fixed_info: WSIMeta,
        transform: np.ndarray,
    ) -> None:
        """Set the tile grid and initialise the moving slide transformer."""
        super().__init__(moving_path)
        self.info = copy.copy(fixed_info)
        self.info.file_path = self.input_path
        self.transformer = AffineWSITransformer(WSIReader.open(moving_path), transform)

    def read_rect(
        self: _AffineComparisonReader,
        location: IntPair,
        size: IntPair,
        resolution: Resolution = 0,
        units: Units = "level",
        **_kwargs: object,
    ) -> np.ndarray:
        """Read the requested tile using the notebook's affine helper."""
        return self.transformer.read_rect(
            location, size, resolution=resolution, units=units
        )


class TileServer(Flask):
    """A Flask app to display Zoomify tiles as a slippery map.

    Args:
        title (str):
            The title of the tile server, displayed in the browser as
            the page title.
        layers (Dict[str, WSIReader | str] | List[WSIReader | str]):
            A dictionary mapping layer names to image paths, annotation paths,
            or :obj:`WSIReader` objects to display. The dictionary should have
            a 'slide' key which is the base slide for the visualization.
            May also be a list, in which case generic names 'slide', 'layer-1',
            'layer-2' etc. will be used. First entry in list will be assumed to
            be the base slide. If a layer is a single-channel low-res overlay,
            it will be colourized using the 'viridis' colourmap.
        legacy (bool):
            Whether to use the legacy OpenLayers viewer behaviour (show-wsi)
            or to use the experimental viewer (visualize-beta). Defaults to True.
        slide_directory (str or Path or None):
            Directory containing slides available to the experimental viewer.
        overlay_directory (str or Path or None):
            Directory containing overlays available to the experimental viewer.

    Examples:
        >>> from tiatoolbox.wsicore.wsireader import WSIReader
        >>> from tiatoolbox.visualization.tileserver import TileServer
        >>> wsi = WSIReader.open("CMU-1.svs")
        >>> app = TileServer(
        ...     title="Testing TileServer",
        ...     layers={
        ...         "My SVS": wsi,
        ...     },
        ... )
        >>> app.run()

    """

    def __init__(  # noqa: PLR0915
        self: TileServer,
        title: str,
        layers: dict[str, WSIReader | str] | list[WSIReader | str],
        renderer: AnnotationRenderer | None = None,
        *,
        legacy: bool = True,
        slide_directory: str | Path | None = None,
        overlay_directory: str | Path | None = None,
    ) -> None:
        """Initialize :class:`TileServer`."""
        super().__init__(
            __name__,
            template_folder=data._local_sample_path(  # noqa: SLF001
                Path("visualization") / "templates",
            ),
            static_url_path="",
            static_folder=data._local_sample_path(  # noqa: SLF001
                Path("visualization") / "static",
            ),
        )
        self.title = title
        self.legacy = legacy

        self.slide_directory = (
            Path(slide_directory).expanduser().resolve()
            if slide_directory is not None
            else None
        )

        self.overlay_directory = (
            Path(overlay_directory).expanduser().resolve()
            if overlay_directory is not None
            else None
        )

        self.layers = {}
        self.pyramids = {}
        self.renderer = renderer
        self.overlap = 0
        if renderer is None:  # pragma: no branch
            self.renderer = AnnotationRenderer(
                score_prop="type",
                thickness=-1,
                edge_thickness=1,
                zoomed_out_strat="scale",
                max_scale=8,
                blur_radius=0,
            )
        self.slide_mpps = {}
        self.renderers = {}
        self.overlaps = {}

        # Generic layer names if none provided.
        if isinstance(layers, list):
            layers_dict = {"slide": layers[0]}
            for i, p in enumerate(layers[1:]):
                layers_dict[f"layer-{i + 1}"] = p
            layers = layers_dict
        # Set up the layer dict.
        meta = None
        # if layers provided directly, not using with app,
        # so just set default session_id
        self.default_session_id = len(layers) > 0
        if self.default_session_id:
            self.layers["default"] = {}
            self.pyramids["default"] = {}
            self.renderers["default"] = copy.deepcopy(self.renderer)
        for i, (key, layer) in enumerate(layers.items()):
            layer = self._get_layer_as_wsireader(layer, meta)  # noqa: PLW2901

            self.layers["default"][key] = layer

            if isinstance(layer, WSIReader):
                self.pyramids["default"][key] = ZoomifyGenerator(layer)
            else:
                self.pyramids["default"][key] = layer  # it's an AnnotationTileGenerator

            if i == 0:
                meta = layer.info  # base slide info
                self.slide_mpps["default"] = meta.mpp

        self.route(
            "/tileserver/layer/<layer>/<session_id>/zoomify/TileGroup<int:tile_group>/"
            "<int:z>-<int:x>-<int:y>@<int:res>x.jpg",
        )(
            self.zoomify,
        )
        self.route("/")(self.index)
        self.route("/tileserver/session_id")(self.session_id)
        self.route("/tileserver/files/<kind>", methods=["GET"])(
            self.get_configured_files,
        )
        self.route("/tileserver/color_prop", methods=["PUT"])(self.change_prop)
        self.route("/tileserver/slide", methods=["PUT"])(self.change_slide)
        self.route("/tileserver/slide", methods=["DELETE"])(self.remove_slide)
        self.route("/tileserver/clear_overlays", methods=["PUT"])(self.clear_overlays)
        self.route("/tileserver/cmap", methods=["PUT"])(self.change_mapper)
        self.route(
            "/tileserver/annotation_colours",
            methods=["PUT"],
        )(self.get_annotation_colours)
        self.route(
            "/tileserver/annotation_opacities",
            methods=["PUT"],
        )(self.change_annotation_opacities)
        self.route(
            "/tileserver/annotations",
            methods=["PUT"],
        )(self.load_annotations)
        if not self.legacy:
            self.route("/tileserver/overlay/types", methods=["POST"])(
                self.inspect_overlay_types,
            )
        self.route("/tileserver/overlay", methods=["PUT"])(self.change_overlay)
        self.route(
            "/tileserver/overlay/<layer>",
            methods=["DELETE"],
        )(self.remove_overlay)
        self.route("/tileserver/commit", methods=["POST"])(self.commit_db)
        self.route("/tileserver/renderer/<prop>", methods=["PUT"])(self.update_renderer)
        self.route("/tileserver/reset/<session_id>", methods=["PUT"])(self.reset)
        self.route("/tileserver/secondary_cmap", methods=["PUT"])(
            self.change_secondary_cmap,
        )
        self.route("/tileserver/prop_names/<ann_type>")(self.get_properties)
        self.route("/tileserver/prop_values/<prop>/<ann_type>")(
            self.get_property_values,
        )
        self.route("/tileserver/color_prop", methods=["GET"])(self.get_color_prop)
        self.route("/tileserver/slide", methods=["GET"])(self.get_slide)
        self.route("/tileserver/cmap", methods=["GET"])(self.get_mapper)
        self.route("/tileserver/annotations", methods=["GET"])(self.get_annotations)
        self.route("/tileserver/overlay", methods=["GET"])(self.get_overlay)
        self.route("/tileserver/renderer/<prop>", methods=["GET"])(self.get_renderer)
        self.route("/tileserver/secondary_cmap", methods=["GET"])(
            self.get_secondary_cmap,
        )
        self.route("/tileserver/tap_query/<x>/<y>")(self.tap_query)
        self.route("/tileserver/prop_range", methods=["PUT"])(self.prop_range)
        self.route("/tileserver/channels", methods=["GET"])(self.get_channels)
        self.route("/tileserver/channels", methods=["PUT"])(self.set_channels)
        self.route("/tileserver/enhance", methods=["PUT"])(self.set_enhance)
        self.route("/tileserver/shutdown", methods=["POST"])(self.shutdown)
        self.route("/tileserver/sessions", methods=["GET"])(self.sessions)
        self.route("/tileserver/healthcheck", methods=["GET"])(self.healthcheck)

    def _get_session_id(self: TileServer) -> str:
        """Get the session_id from the request.

        Returns:
            str: The session_id name.

        """
        if self.default_session_id:
            return "default"
        return request.cookies.get("session_id")

    @staticmethod
    def _get_cmap(cmap: str | dict) -> Colormap:
        """Get the colourmap from the string sent."""
        if cmap == "None":
            return colormaps["jet"]
        if isinstance(cmap, str):
            return colormaps[cmap]

        def cmapp(x: Colormap) -> Colormap:
            """Dictionary colormap callable wrapper."""
            return cmap[x]

        return cmapp

    def _get_layer_as_wsireader(
        self: TileServer,
        layer: str | np.ndarray | WSIReader,
        meta: WSIMeta,
    ) -> WSIReader:
        """Gets appropriate image provider for layer.

        Args:
            layer (str | ndarray | WSIReader):
                A reference to an image or annotations to be displayed.
            meta (WSIMeta):
                The metadata of the base slide.

        Returns:
            WSIReader or AnnotationTileGenerator:
                The appropriate image source for the layer.

        """
        if isinstance(layer, (str, Path)):
            layer_path = Path(layer)
            if layer_path.suffix in [".jpg", ".png"]:
                # Assume it's a low-res heatmap.
                layer = np.array(Image.open(layer_path))
            elif layer_path.suffix == ".db":
                # Assume it's an annotation store.
                layer = AnnotationTileGenerator(
                    meta,
                    SQLiteStore(layer_path),
                    self.renderers["default"],
                    overlap=self.overlap,
                )
            elif layer_path.suffix == ".geojson":
                # Assume annotations in geojson format
                layer = AnnotationTileGenerator(
                    meta,
                    SQLiteStore.from_geojson(layer_path),
                    self.renderers["default"],
                    overlap=self.overlap,
                )
            else:
                # Assume it's a WSI.
                return WSIReader.open(layer_path)

        if isinstance(layer, np.ndarray):
            # Make into rgb if single channel.
            layer = colourise_image(layer)
            return VirtualWSIReader(layer, info=meta)

        if isinstance(layer, AnnotationStore):
            layer = AnnotationTileGenerator(
                meta,
                layer,
                self.renderers["default"],
                overlap=self.overlap,
            )

        return layer

    def zoomify(
        self: TileServer,
        layer: str,
        session_id: str,
        tile_group: int,  # skipcq: PYL-W0613  #noqa: ARG002
        z: int,
        x: int,
        y: int,
        res: int,
    ) -> Response:
        """Serve a Zoomify tile for a particular layer.

        Note that this should not be called directly, but will be called
        automatically by the Flask framework when a client requests a
        tile at the registered URL.

        Args:
            layer (str):
                The layer name.
            session_id (str):
                Session ID. Unique ID to disambiguate requests from different sessions.
            tile_group (int):
                The tile group. Currently unused.
            z (int):
                The zoom level.
            x (int):
                The x coordinate.
            y (int):
                The y coordinate.
            res (int):
                Resolution to save the tiles at.
                Helps to specify high resolution tiles. Valid options are 1 and 2.

        Returns:
            flask.Response:
                The tile image response.

        """
        try:
            pyramid = self.pyramids[session_id][layer]
            if isinstance(self.layers[session_id][layer], VirtualWSIReader):
                interpolation = "nearest"
                transparent_value = 0
            else:
                interpolation = "optimize"
                transparent_value = None
            if isinstance(pyramid, AnnotationTileGenerator):
                interpolation = None
        except KeyError:
            return Response("Layer not found", status=404)
        try:
            tile_image = pyramid.get_tile(
                level=z,
                x=x,
                y=y,
                res=res,
                interpolation=interpolation,
                transparent_value=transparent_value,
            )
        except IndexError:
            return Response("Tile not found", status=404)
        image_io = io.BytesIO()
        tile_image.save(image_io, format="webp")
        image_io.seek(0)
        return send_file(image_io, mimetype="image/webp")

    @staticmethod
    def update_types(sq: AnnotationStore) -> tuple:
        """Get the available types from the store."""
        types = sq.pquery("props['type']")
        types = [t for t in types if t is not None]
        return tuple(types)

    @staticmethod
    def annotation_colours(
        types: list,
        palette_name: str | None = None,
    ) -> dict:
        """Return deterministic qualitative colours for annotation types."""
        qualitative_palettes = (
            "Set1",
            "Set2",
            "Set3",
            "Dark2",
            "Accent",
            "Paired",
            "tab10",
            "tab20",
            "tab20b",
            "tab20c",
        )

        # Matplotlib stores related shades next to each other in these palettes.
        # Spread similar shades apart so early class colours are easier to distinguish.
        palette_index_orders = {
            "Set1": (
                0,
                1,
                2,
                3,
                4,
                7,
                5,
                6,
                8,
            ),
            "Paired": (
                1,
                3,
                5,
                7,
                9,
                11,
                0,
                2,
                4,
                6,
                8,
                10,
            ),
            "tab20": (
                0,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                18,
                1,
                3,
                5,
                7,
                9,
                11,
                13,
                15,
                17,
                19,
            ),
            "tab20b": (
                0,
                4,
                8,
                12,
                1,
                5,
                9,
                13,
                2,
                6,
                10,
                14,
                3,
                7,
                11,
                15,
            ),
            "tab20c": (
                0,
                4,
                8,
                12,
                1,
                5,
                9,
                13,
                2,
                6,
                10,
                14,
                3,
                7,
                11,
                15,
            ),
        }

        if palette_name is None:
            palette = []

            palette_names = (
                "Set1",
                "Dark2",
                "Accent",
                "tab10",
                "Paired",
                "Set3",
                "Set2",
                "tab20",
                "tab20b",
                "tab20c",
            )
        else:
            if palette_name not in qualitative_palettes:
                msg = f"Unsupported annotation palette: {palette_name}"
                raise ValueError(msg)

            palette = []

            palette_names = (
                palette_name,
                *(name for name in qualitative_palettes if name != palette_name),
            )

        for cmap_name in palette_names:
            colours = colormaps[cmap_name].colors
            indices = palette_index_orders.get(
                cmap_name,
                range(len(colours)),
            )

            for index in indices:
                rgba = (
                    *map(
                        float,
                        colours[index][:3],
                    ),
                    1.0,
                )

                if rgba not in palette:
                    palette.append(rgba)

        type_keys = sorted(
            {
                (f"{type(annotation_type).__name__}:{annotation_type}")
                for annotation_type in types
            },
        )

        colour_by_type = {
            type_key: palette[index % len(palette)]
            for index, type_key in enumerate(
                type_keys,
            )
        }

        values = [
            colour_by_type[(f"{type(annotation_type).__name__}:{annotation_type}")]
            for annotation_type in types
        ]

        return {
            "keys": types,
            "values": values,
        }

    @staticmethod
    def decode_safe_name(name: str) -> Path:
        """Decode a URL-safe name."""
        return Path(urllib.parse.unquote(name).replace("\\", os.sep))

    @staticmethod
    def _get_public_path_prefix(kind: str) -> str:
        """Return the browser-facing prefix for a configured file type."""
        if kind == "slide":
            return "slides"

        if kind == "overlay":
            return "overlays"

        msg = "Invalid configured file type."
        raise ValueError(msg)

    def _get_configured_directory(
        self: TileServer,
        kind: str,
    ) -> Path | None:
        """Return the configured directory for a file type."""
        if kind == "slide":
            return self.slide_directory

        if kind == "overlay":
            return self.overlay_directory

        msg = "Invalid configured file type."
        raise ValueError(msg)

    @staticmethod
    def _load_overlay_config(
        directory: Path,
        kind: str,
    ) -> dict | None:
        """Load the first overlay config file, if available."""
        if kind != "overlay":
            return None

        config_files = sorted(
            directory.glob("*config.json"),
        )

        if not config_files:
            return None

        with config_files[0].open() as file_handle:
            return json.load(file_handle)

    @staticmethod
    def _is_overlay_config_file(
        path: Path,
        directory: Path,
        kind: str,
    ) -> bool:
        """Return whether a path is an overlay config file."""
        return (
            kind == "overlay"
            and path.parent == directory
            and path.name.endswith("config.json")
        )

    @staticmethod
    def _is_directory_image(path: Path) -> bool:
        """Return whether a directory represents a supported image."""
        if not path.is_dir():
            return False

        if path.suffix.lower() == ".zarr":
            return is_ngff(path)

        return is_dicom(path)

    @staticmethod
    def _is_image_overlay(path: Path) -> bool:
        """Return whether a configured overlay is an image."""
        suffix = path.suffix.lower()

        if suffix in {
            ".jpg",
            ".png",
            ".tif",
            ".tiff",
            ".svs",
            ".ndpi",
            ".mrxs",
        }:
            return True

        if suffix == ".zarr":
            return is_ngff(path)

        return is_dicom(path)

    def _get_public_file_path(
        self: TileServer,
        file_path: Path,
        kind: str,
    ) -> str:
        """Return a browser-safe path for a configured file."""
        if self.legacy:
            return str(file_path)

        directory = self._get_configured_directory(kind)

        if directory is None:
            return file_path.name

        try:
            relative_path = file_path.resolve().relative_to(directory)
        except ValueError:
            return file_path.name

        prefix = self._get_public_path_prefix(kind)

        return PurePosixPath(
            prefix,
            *relative_path.parts,
        ).as_posix()

    def _resolve_client_file_path(
        self: TileServer,
        file_path: str,
        kind: str,
    ) -> Path:
        """Resolve a browser-facing path inside a configured directory."""
        if self.legacy:
            return self.decode_safe_name(file_path)

        directory = self._get_configured_directory(kind)

        if directory is None:
            msg = "Configured file directory is unavailable."
            raise ValueError(msg)

        decoded_path = urllib.parse.unquote(file_path).replace("\\", "/")
        public_path = PurePosixPath(decoded_path)
        prefix = self._get_public_path_prefix(kind)

        if (
            public_path.is_absolute()
            or not public_path.parts
            or public_path.parts[0] != prefix
            or len(public_path.parts) == 1
        ):
            msg = "Invalid configured file path."
            raise ValueError(msg)

        relative_path = Path(*public_path.parts[1:])
        resolved_path = (directory / relative_path).resolve()

        try:
            resolved_path.relative_to(directory)
        except ValueError as exc:
            msg = "Invalid configured file path."
            raise ValueError(msg) from exc

        if not (resolved_path.is_file() or self._is_directory_image(resolved_path)):
            msg = "Configured file does not exist."
            raise ValueError(msg)

        return resolved_path

    def get_ann_layer(
        self: TileServer,
        session_id: str,
        layer_name: str | None = None,
    ) -> AnnotationTileGenerator:
        """Get an annotation layer for a session."""
        if layer_name is not None:
            layer = self.pyramids[session_id].get(layer_name)

            if isinstance(layer, AnnotationTileGenerator):
                return layer

            msg = f"Annotation layer not found: {layer_name}"
            raise ValueError(msg)

        for layer in self.pyramids[session_id].values():
            if isinstance(layer, AnnotationTileGenerator):
                return layer

        msg = "No annotation layer found."
        raise ValueError(msg)

    def _get_annotation_renderer(
        self: TileServer,
        session_id: str,
        layer_name: str | None = None,
    ) -> AnnotationRenderer:
        """Get the renderer for an annotation layer or session."""
        if layer_name is None:
            return self.renderers[session_id]

        return self.get_ann_layer(
            session_id,
            layer_name,
        ).renderer

    def index(self: TileServer) -> Response:
        """Serve the index page.

        Returns:
            flask.Response:
                The index page.

        """
        if not self.legacy:
            return make_response(
                render_template(
                    "index.html",
                    title=self.title,
                    layers="[]",
                ),
            )

        session_id = self._get_session_id()
        new_session_id = None

        if session_id is None or session_id not in self.layers:
            new_session_id = self._create_session()
            session_id = new_session_id

        layers = [
            {
                "name": name,
                "url": f"/tileserver/layer/{name}/{session_id}/zoomify/"
                "{TileGroup}/{z}-{x}-{y}@1x.jpg",
                "size": [int(x) for x in layer.info.slide_dimensions],
                "mpp": float(np.mean(layer.info.mpp)),
            }
            for name, layer in self.layers[session_id].items()
        ]

        response = make_response(
            render_template(
                "index_legacy.html",
                title=self.title,
                layers=json.dumps(layers),
            ),
        )

        if new_session_id is not None:
            response.set_cookie(
                "session_id",
                new_session_id,
                httponly=True,
                samesite="Lax",
            )

        return response

    def change_prop(self: TileServer) -> str:
        """Change the property to colour annotations by."""
        prop = request.form["prop"]
        session_id = self._get_session_id()
        self.renderers[session_id].score_prop = json.loads(prop)

        return "done"

    def _create_session(self: TileServer) -> str:
        """Create and initialise a TileServer session."""
        session_id = "default" if self.default_session_id else secrets.token_urlsafe(16)

        self.renderers[session_id] = copy.deepcopy(self.renderer)
        self.overlaps[session_id] = 0
        self.layers[session_id] = {}
        self.pyramids[session_id] = {}

        return session_id

    def session_id(self: TileServer) -> Response:
        """Set up a new session."""
        if self.legacy:
            resp = make_response("done")
            session_id = (
                "default" if self.default_session_id else secrets.token_urlsafe(16)
            )

            resp.set_cookie(
                "session_id",
                session_id,
                httponly=True,
                samesite="Lax",
            )

            self.renderers[session_id] = copy.deepcopy(self.renderer)
            self.overlaps[session_id] = 0
            self.layers[session_id] = {}
            self.pyramids[session_id] = {}

            return resp

        session_id = self._get_session_id()
        new_session_id = None

        if session_id is None or session_id not in self.layers:
            new_session_id = self._create_session()
            session_id = new_session_id

        response = jsonify({"session_id": session_id})

        if new_session_id is not None:
            response.set_cookie(
                "session_id",
                new_session_id,
                httponly=True,
                samesite="Lax",
            )

        return response

    # skipcq: PY-R1000  # noqa: ERA001
    def get_configured_files(
        self: TileServer,
        kind: str,
    ) -> Response:
        """Return files from a configured slide or overlay directory.

        Args:
            kind (str):
                The configured file type. Must be "slide" or "overlay".

        Returns:
            flask.Response:
                A JSON response containing the configured directory, files,
                and overlay configuration when available.

        """
        try:
            directory = self._get_configured_directory(kind)
        except ValueError:
            return Response("Invalid configured file type.", status=400)

        if directory is None:
            return jsonify(
                {
                    "directory": None,
                    "files": [],
                },
            )

        if not directory.is_dir():
            return Response(
                "Configured file directory is unavailable.",
                status=404,
            )

        config = self._load_overlay_config(
            directory,
            kind,
        )

        file_extensions = {
            "slide": {
                ".svs",
                ".ndpi",
                ".tiff",
                ".mrxs",
                ".jpg",
                ".png",
                ".tif",
                ".qptiff",
            },
            "overlay": {
                ".db",
                ".dat",
                ".geojson",
                ".json",
                ".png",
                ".jpg",
                ".tiff",
                ".mrxs",
                ".ndpi",
                ".svs",
                ".tif",
                ".npy",
                ".mha",
            },
        }

        configured_paths = []

        for root, directories, filenames in os.walk(directory):
            root_path = Path(root)

            for dirname in list(directories):
                path = root_path / dirname

                if not path.resolve().is_relative_to(directory):
                    directories.remove(dirname)
                    continue

                if path.suffix.lower() == ".zarr":
                    directories.remove(dirname)

                    if self._is_directory_image(path):
                        configured_paths.append(path)

                    continue

                if self._is_directory_image(path):
                    directories.remove(dirname)
                    configured_paths.append(path)

            for filename in filenames:
                path = root_path / filename

                if (
                    not self._is_overlay_config_file(
                        path,
                        directory,
                        kind,
                    )
                    and path.suffix.lower() in file_extensions[kind]
                    and path.resolve().is_relative_to(
                        directory,
                    )
                ):
                    configured_paths.append(path)

        configured_paths.sort(
            key=lambda path: (
                len(path.relative_to(directory).parts),
                path.relative_to(directory).as_posix().casefold(),
            ),
        )

        files = [
            {
                "name": path.relative_to(directory).as_posix(),
                "path": self._get_public_file_path(path, kind),
            }
            for path in configured_paths
        ]

        public_directory = (
            str(directory) if self.legacy else self._get_public_path_prefix(kind)
        )

        response_data = {
            "directory": public_directory,
            "files": files,
        }

        if config is not None:
            response_data["config"] = config

        return jsonify(response_data)

    def reset(self: TileServer, session_id: str) -> str:
        """Reset the tileserver."""
        del self.layers[session_id]
        del self.pyramids[session_id]
        del self.slide_mpps[session_id]
        del self.renderers[session_id]
        del self.overlaps[session_id]
        return "done"

    def change_slide(self: TileServer) -> str | Response:
        """Change the slide."""
        session_id = self._get_session_id()
        try:
            slide_path = self._resolve_client_file_path(
                request.form["slide_path"],
                "slide",
            )
        except ValueError:
            return Response("Invalid slide path.", status=400)

        self.layers[session_id] = {"slide": WSIReader.open(Path(slide_path))}

        if self.layers[session_id]["slide"].info.file_path is None:
            self.layers[session_id]["slide"].info.file_path = str(slide_path)

        self.pyramids[session_id] = {
            "slide": ZoomifyGenerator(self.layers[session_id]["slide"], tile_size=256),
        }
        if self.layers[session_id]["slide"].info.mpp is None:
            self.layers[session_id]["slide"].info.mpp = [1, 1]
        self.slide_mpps[session_id] = self.layers[session_id]["slide"].info.mpp

        return "done"

    def remove_slide(self: TileServer) -> Response:
        """Remove the current slide and its overlays."""
        session_id = self._get_session_id()

        if session_id is None or session_id not in self.layers:
            return Response("Session not found.", status=404)

        self.layers[session_id] = {}
        self.pyramids[session_id] = {}
        self.slide_mpps.pop(session_id, None)

        return Response("done", status=200)

    def clear_overlays(self: TileServer) -> str:
        """Clear all overlays."""
        session_id = self._get_session_id()
        slide_layer = self.layers[session_id]["slide"]
        self.layers[session_id] = {"slide": slide_layer}
        self.pyramids[session_id] = {
            "slide": ZoomifyGenerator(slide_layer, tile_size=256),
        }
        return "done"

    def remove_overlay(self: TileServer, layer: str) -> Response:
        """Remove an overlay layer."""
        session_id = self._get_session_id()

        if layer == "slide":
            return Response("Cannot remove the slide.", status=400)

        if layer not in self.layers[session_id]:
            return Response("Layer not found.", status=404)

        self.layers[session_id].pop(layer)
        self.pyramids[session_id].pop(layer, None)

        return Response("done", status=200)

    def get_annotation_colours(
        self: TileServer,
    ) -> Response:
        """Return colours for annotation types."""
        types = json.loads(
            request.form["types"],
        )

        palette_name = request.form.get(
            "palette",
        )

        try:
            colours = self.annotation_colours(
                types,
                palette_name,
            )
        except ValueError:
            logger.warning(
                "Invalid annotation colour request.",
                exc_info=True,
            )

            return Response(
                "Invalid annotation colour request.",
                status=400,
            )

        return jsonify(colours)

    def change_annotation_opacities(self: TileServer) -> str:
        """Change fill opacity for annotation types."""
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")

        renderer = self._get_annotation_renderer(
            session_id,
            layer_name,
        )

        opacity_map = json.loads(
            request.form["opacities"],
        )

        renderer.type_opacities = dict(
            zip(
                opacity_map["keys"],
                opacity_map["values"],
                strict=False,
            )
        )

        return "done"

    def change_mapper(self: TileServer) -> str:
        """Change the colour mapper for the overlay."""
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")
        renderer = self._get_annotation_renderer(
            session_id,
            layer_name,
        )

        cmap = json.loads(request.form["cmap"])

        if isinstance(cmap, dict):
            cmap = dict(
                zip(
                    cmap["keys"],
                    cmap["values"],
                    strict=False,
                )
            )
            renderer.score_fn = lambda x: x

        renderer.mapper = cmap
        renderer.function_mapper = None

        return "done"

    def change_secondary_cmap(self: TileServer) -> str:
        """Change the type-specific colour mapper for the overlay."""
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")
        renderer = self._get_annotation_renderer(
            session_id,
            layer_name,
        )
        cmap = json.loads(request.form["cmap"])
        type_id = request.form["type_id"]
        prop = request.form["prop"]
        mapper = self._get_cmap(cmap)

        prop_range = json.loads(
            request.form.get(
                "range",
                "null",
            ),
        )

        if prop_range is not None and isinstance(cmap, str):
            minimum, maximum = prop_range

            if minimum == maximum:
                maximum = minimum + 1

            base_mapper = mapper

            def normalised_mapper(
                value: float,
            ) -> tuple[float, ...]:
                """Map a value normalised to the configured property range."""
                normalised_value = round(
                    (value - minimum) / (maximum - minimum),
                    15,
                )

                return base_mapper(
                    normalised_value,
                )

            mapper = normalised_mapper

        cmap_dict = {
            "type": json.loads(type_id),
            "score_prop": prop,
            "mapper": mapper,
        }

        renderer.secondary_cmap = cmap_dict

        return "done"

    def update_renderer(self: TileServer, prop: str) -> str:
        """Update a property in the renderer.

        Args:
            prop (str): The property to update.

        """
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")

        renderer = self._get_annotation_renderer(
            session_id,
            layer_name,
        )

        val = request.form["val"]
        val = json.loads(val)

        if val in ["None", "null"]:
            val = None

        renderer.__setattr__(prop, val)

        if prop == "blur_radius":
            self.overlaps[session_id] = int(1.5 * val)
            self.get_ann_layer(
                session_id,
                layer_name,
            ).overlap = self.overlaps[session_id]

        return "done"

    def load_annotations(self: TileServer) -> str:
        """Load annotations from a dat file.

        Adds to an existing store if one is already present,
        otherwise creates a new store.

        Returns:
            str: A jsonified list of types.

        """
        session_id = self._get_session_id()
        file_path = request.form["file_path"]
        file_path = self.decode_safe_name(file_path)

        for layer in self.pyramids[session_id].values():
            if isinstance(layer, AnnotationTileGenerator):
                to_add = SQLiteStore(file_path)
                layer.store.append_many(list(to_add.values()))
                to_add.close()
                types = self.update_types(layer.store)
                return json.dumps(types)

        sq = SQLiteStore(file_path)

        self.pyramids[session_id]["overlay"] = AnnotationTileGenerator(
            self.layers[session_id]["slide"].info,
            sq,
            self.renderers[session_id],
            overlap=self.overlaps[session_id],
        )
        self.layers[session_id]["overlay"] = self.pyramids[session_id]["overlay"]
        types = self.update_types(sq)
        return json.dumps(types)

    def change_overlay(self: TileServer) -> str | Response:
        """Change or add an overlay.

        An explicit layer name allows multiple overlays to coexist.
        Loading an overlay with the same layer name replaces the
        existing layer.

        Returns:
            str:
                A jsonified list of annotation types or the updated layer name.

        """
        session_id = self._get_session_id()
        try:
            overlay_path = self._resolve_client_file_path(
                request.form["overlay_path"],
                "overlay",
            )
        except ValueError:
            return Response("Invalid overlay path.", status=400)
        layer_name = request.form.get("layer_name")

        moving_layer = request.form.get("moving_layer")
        if moving_layer is not None and overlay_path.suffix.lower() in {".mha", ".npy"}:
            return self._add_registration_layer(
                session_id, overlay_path, moving_layer, layer_name
            )

        # Get other session id
        session_ids = list(self.layers.keys())
        session_ids.remove(session_id)

        # Get the first remaining session_id (if any exist)
        other_session_id = session_ids[0] if session_ids else None

        if overlay_path.suffix in [".npy", ".mha"]:
            return self._handle_registration_overlay(
                session_id,
                overlay_path,
                other_session_id,
            )

        if self._is_image_overlay(overlay_path):
            return self._add_image_overlay(
                session_id,
                overlay_path,
                layer_name=layer_name,
            )

        return self._add_annotation_overlay(
            session_id,
            overlay_path,
            layer_name=layer_name,
        )

    def _add_registration_layer(
        self: TileServer,
        session_id: str,
        transform_path: Path,
        moving_layer: str,
        layer_name: str | None,
    ) -> str | Response:
        """Serve a moving slide warped to the primary slide's coordinates."""
        layers = self.layers.get(session_id, {})
        fixed = layers.get("slide")
        moving = layers.get(moving_layer)
        if not isinstance(fixed, WSIReader) or not isinstance(moving, WSIReader):
            return Response("Load the fixed and moving images first.", status=400)

        if (
            not layer_name
            or "/" in layer_name
            or layer_name in {"slide", "overlay"}
            or layer_name in layers
        ):
            return Response("Choose a new comparison layer name.", status=400)

        fixed_path = fixed.info.file_path
        moving_path = moving.info.file_path
        if fixed_path is None or moving_path is None:
            return Response("Both images must have file paths.", status=400)

        warped: WSIReader
        if transform_path.suffix.lower() == ".npy":
            transform = np.load(transform_path, allow_pickle=False)
            warped = _AffineComparisonReader(moving_path, fixed.info, transform)
        else:
            warped = TransformedWSIReader(
                moving_path, target_img=fixed_path, transform=transform_path
            )

        if warped.info.slide_dimensions != fixed.info.slide_dimensions:
            return Response("The warped image has different dimensions.", status=400)

        pyramid = ZoomifyGenerator(warped)
        layers[layer_name] = warped
        self.pyramids[session_id][layer_name] = pyramid
        return json.dumps(layer_name)

    def _handle_registration_overlay(
        self,
        session_id: str,
        overlay_path: Path,
        other_session_id: str | None,
    ) -> str:
        def _apply_transform(source_fp: str, target_fp: str) -> None:
            # loading a registration transformation
            self.layers[session_id]["slide"] = TransformedWSIReader(
                source_fp,
                target_img=target_fp,
                transform=overlay_path,
            )
            self.pyramids[session_id]["slide"] = ZoomifyGenerator(
                self.layers[session_id]["slide"]
            )

        if other_session_id is not None:
            logger.warning("Using slide in other window as target slide.")
            _apply_transform(
                self.layers[session_id]["slide"].info.file_path,
                self.layers[other_session_id]["slide"].info.file_path,
            )
            return json.dumps("slide")

        layer_keys = [
            k for k in self.layers[session_id] if k not in ["slide", "overlay"]
        ]
        layer_keys.reverse()  # try newest first
        for key in layer_keys:
            target_fp = self.layers[session_id][key].info.file_path
            if Path(target_fp).suffix in [".tiff", ".svs", ".ndpi", ".mrxs"]:
                logger.warning(
                    "Using slide as source and last overlay as target for registration."
                )
                _apply_transform(
                    self.layers[session_id]["slide"].info.file_path,
                    target_fp,
                )
                return json.dumps("slide")

        logger.warning(
            "No suitable overlay found. Using current slide as target. "
            "This may display incorrectly if dimensions differ."
        )
        _apply_transform(
            self.layers[session_id]["slide"].info.file_path,
            self.layers[session_id]["slide"].info.file_path,
        )
        return json.dumps("slide")

    @staticmethod
    def _open_image_overlay(
        overlay_path: Path,
        slide_info: WSIMeta | None = None,
    ) -> WSIReader:
        """Open an image overlay, using the target slide geometry when supplied."""
        if overlay_path.suffix == ".tiff":
            mpp = slide_info.mpp[0] if slide_info is not None else None
            return OpenSlideWSIReader(overlay_path, mpp=mpp)

        if overlay_path.suffix in {".jpg", ".png"}:
            info = copy.deepcopy(slide_info)
            if info is not None:
                info.file_path = str(overlay_path)
            return VirtualWSIReader(overlay_path, info=info)

        return WSIReader.open(overlay_path)

    def _add_image_overlay(
        self,
        session_id: str,
        overlay_path: Path,
        layer_name: str | None = None,
    ) -> str:
        layer = layer_name or overlay_path.stem

        if layer_name is None and layer in self.layers[session_id]:
            # Preserve the existing behaviour for callers which do not
            # provide an explicit layer name.
            layer = overlay_path.name

        self.layers[session_id][layer] = self._open_image_overlay(
            overlay_path,
            self.layers[session_id]["slide"].info,
        )

        self.pyramids[session_id][layer] = ZoomifyGenerator(
            self.layers[session_id][layer]
        )

        return json.dumps(layer)

    @staticmethod
    def _open_annotation_store(overlay_path: Path) -> AnnotationStore:
        """Open an annotation overlay without attaching it to a viewer session."""
        if overlay_path.suffix == ".db":
            return SQLiteStore(overlay_path, auto_commit=False)

        if overlay_path.suffix == ".dat":
            return store_from_dat(overlay_path)

        if overlay_path.suffix != ".geojson":
            msg = f"Unsupported annotation overlay format: {overlay_path.suffix}"
            raise ValueError(msg)

        def unpack_qupath(ann: Annotation) -> Annotation:
            props = ann.properties

            if "measurements" in props:
                measurements = props.pop("measurements")
                for key, value in measurements.items():
                    props[key] = value

            if "objectType" in props:
                props["type"] = props.pop("objectType")

            return ann

        return SQLiteStore.from_geojson(overlay_path, transform=unpack_qupath)

    @staticmethod
    def _has_snapshot_property(store: AnnotationStore, prop: str) -> bool:
        """Check that every annotation has a finite value for the selected property."""
        if prop.lower() in {"type", "class"}:
            return False

        def has_numeric_value(properties: dict) -> bool:
            value = properties.get(prop)
            return (
                isinstance(value, (int, float))
                and -sys.float_info.max <= value <= sys.float_info.max
            )

        return store.pquery(has_numeric_value) == {True}

    def inspect_overlay_types(self: TileServer) -> Response:
        """Inspect a configured overlay without attaching it to the viewer."""
        try:
            path = self._resolve_client_file_path(
                request.form.get("overlay_path", ""),
                "overlay",
            )
        except ValueError:
            return Response("Snapshot overlay is unavailable.", status=404)

        if self._is_image_overlay(path):
            try:
                reader = self._open_image_overlay(path)
            except (OSError, ValueError, OpenSlideError, FileNotSupportedError):
                return Response("Unreadable snapshot image overlay.", status=422)

            if isinstance(reader, OpenSlideWSIReader):
                reader.openslide_wsi.close()
            return jsonify(None)

        if path.suffix not in {".db", ".dat", ".geojson"}:
            return Response("Unsupported snapshot overlay format.", status=422)

        store = self._open_annotation_store(path)
        try:
            prop = request.form.get("property")
            if prop is not None and not self._has_snapshot_property(store, prop):
                return Response(
                    "Unavailable snapshot annotation property.",
                    status=422,
                    mimetype="text/plain",
                )
            return jsonify(self.update_types(store))
        finally:
            store.close()

    def _add_annotation_overlay(
        self,
        session_id: str,
        overlay_path: Path,
        layer_name: str | None = None,
    ) -> str:
        is_named_layer = layer_name is not None
        sq = self._open_annotation_store(overlay_path)

        if overlay_path.suffix != ".db":
            # Use a different temporary database for each named layer.
            temp_layer_name = layer_name or "overlay"
            tmp_path = (
                Path(tempfile.gettempdir()) / f"temp_{session_id}_{temp_layer_name}.db"
            )
            sq.dump(tmp_path)
            sq = SQLiteStore(tmp_path)

        if layer_name is None:
            # Preserve the existing single-annotation-layer behaviour
            # for callers which do not supply an explicit layer name.
            for layer in self.pyramids[session_id].values():
                if isinstance(layer, AnnotationTileGenerator):
                    layer.store = sq

                    logger.info(
                        "Loaded %d annotations.",
                        len(sq),
                    )

                    types = self.update_types(layer.store)

                    return json.dumps(types)

            layer_name = "overlay"

        renderer = (
            copy.deepcopy(
                self.renderers[session_id],
            )
            if is_named_layer
            else self.renderers[session_id]
        )

        self.pyramids[session_id][layer_name] = AnnotationTileGenerator(
            self.layers[session_id]["slide"].info,
            sq,
            renderer,
            overlap=self.overlaps[session_id],
        )

        self.layers[session_id][layer_name] = self.pyramids[session_id][layer_name]

        logger.info(
            "Loaded %d annotations as layer '%s'.",
            len(sq),
            layer_name,
        )

        types = self.update_types(sq)

        return json.dumps(types)

    def get_properties(self: TileServer, ann_type: str) -> str:
        """Get all the properties of the annotations in the store.

        Args:
            ann_type (str): The type of annotations to get the properties for.

        Returns:
            str: A jsonified list of the properties.

        """
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")
        where = None

        if ann_type != "all":
            where = f'props["type"]=={ann_type}'

        ann_props = self.get_ann_layer(
            session_id,
            layer_name,
        ).store.pquery(
            select="*",
            where=where,
            unique=False,
        )
        props = []
        for prop_dict in ann_props.values():
            props.extend(list(prop_dict.keys()))
        return json.dumps(list(set(props)))

    def get_property_values(self: TileServer, prop: str, ann_type: str) -> str:
        """Get all the values of a property in the store.

        Args:
            prop (str): The property to get the values of.
            ann_type (str): The type of annotations to get the values for.

        Returns:
            str: A jsonified list of the values of the property.
        """
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")
        where = None
        if ann_type != "all":
            where = f'props["type"]=={ann_type}'
        try:
            layer = self.get_ann_layer(
                session_id,
                layer_name,
            )
        except ValueError:
            return json.dumps([])

        ann_props = layer.store.pquery(
            select=f"props['{prop}']",
            where=where,
            unique=True,
        )
        return json.dumps(list(ann_props))

    def commit_db(self: TileServer) -> str:
        """Commit changes to the current store.

        If the store is not already associated with a .db file,
        the save_path is used to create a new .db file.
        """
        session_id = self._get_session_id()
        save_path = request.form["save_path"]
        save_path = self.decode_safe_name(save_path)

        for layer in self.pyramids[session_id].values():
            if isinstance(layer, AnnotationTileGenerator):
                store_path = layer.store.path

                temp_prefix = f"temp_{session_id}"

                is_temporary_store = store_path.parent == Path(
                    tempfile.gettempdir()
                ) and (
                    store_path.name == f"{temp_prefix}.db"
                    or store_path.name.startswith(f"{temp_prefix}_")
                )

                if (
                    store_path.suffix == ".db"
                    and not is_temporary_store
                    and not str(store_path.parent.name).endswith("bokeh_temp")
                ):
                    logger.info(
                        "%s*.db committed.",
                        store_path.stem,
                    )
                    layer.store.commit()
                else:
                    layer.store.commit()
                    layer.store.dump(str(save_path))
                    logger.info(
                        "db saved to %s.",
                        save_path,
                    )

                return "done"

        return "nothing to save"

    def get_color_prop(self: TileServer) -> Response:
        """Get the property used to color annotations from renderer."""
        session_id = self._get_session_id()
        return jsonify(self.renderers[session_id].score_prop)

    def get_slide(self: TileServer) -> Response:
        """Get the slide metadata."""
        session_id = self._get_session_id()
        info = self.layers[session_id]["slide"].info.as_dict()
        info["file_path"] = self._get_public_file_path(
            Path(info["file_path"]),
            "slide",
        )
        return jsonify(info)

    def get_mapper(self: TileServer) -> Response:
        """Get the mapper used to color annotations from renderer."""
        session_id = self._get_session_id()
        mapper = self.renderers[session_id].raw_mapper
        return jsonify(mapper)

    def get_annotations(self: TileServer) -> Response:
        """Get the annotations in the specified bounds."""
        session_id = self._get_session_id()
        bounds = json.loads(request.form["bounds"])
        where = json.loads(request.form["where"])
        annotations = self.get_ann_layer(session_id).store.query(
            geometry=bounds,
            where=where,
        )
        annotations = [
            {"geom": ann.geometry.wkt, "properties": ann.properties}
            for ann in annotations.values()
        ]
        return jsonify(annotations)

    def get_overlay(self: TileServer) -> Response:
        """Get the overlay info."""
        session_id = self._get_session_id()
        overlay_path = self.get_ann_layer(session_id).store.path

        if overlay_path is None:
            return jsonify("")

        return jsonify(
            self._get_public_file_path(
                Path(overlay_path),
                "overlay",
            ),
        )

    def get_renderer(self: TileServer, prop: str) -> Response:
        """Get the requested property from the renderer."""
        session_id = self._get_session_id()
        return jsonify(getattr(self.renderers[session_id], prop))

    def get_secondary_cmap(self: TileServer) -> Response:
        """Get the secondary cmap from the renderer."""
        session_id = self._get_session_id()
        mapper = self.renderers[session_id].secondary_cmap
        mapper["mapper"] = mapper["mapper"].__class__.__name__
        return jsonify(mapper)

    def tap_query(self: TileServer, x: float, y: float) -> Response:
        """Query for annotations at a point.

        Args:
            x (float): The x coordinate.
            y (float): The y coordinate.

        Returns:
            Response: The selected annotation properties, or detailed
            annotation information when requested.

        """
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")

        anns = self.get_ann_layer(
            session_id,
            layer_name,
        ).store.query(
            Point(x, y),
        )

        if len(anns) == 0:
            return json.dumps({})

        annotation_id, annotation = list(
            anns.items(),
        )[-1]

        if request.args.get("details") == "1":
            return jsonify(
                {
                    "id": str(annotation_id),
                    "properties": annotation.properties,
                    "geometry": mapping(
                        annotation.geometry,
                    ),
                },
            )

        return jsonify(
            annotation.properties,
        )

    def prop_range(self: TileServer) -> str:
        """Set the range which the color mapper will map to.

        It will create an appropriate function to map the range to the
        range [0, 1], and set the renderers score_fn to this function.

        """
        session_id = self._get_session_id()
        layer_name = request.args.get("layer")

        renderer = self._get_annotation_renderer(
            session_id,
            layer_name,
        )

        prop_range = json.loads(request.form["range"])

        if prop_range is None:
            renderer.score_fn = lambda x: x
            return "done"

        minv, maxv = prop_range

        renderer.score_fn = lambda x: (x - minv) / (maxv - minv)

        return "done"

    def get_channels(self: TileServer) -> Response:
        """Get the channels of the slide."""
        session_id = self._get_session_id()
        if isinstance(self.layers[session_id]["slide"].post_proc, MultichannelToRGB):
            if not self.layers[session_id]["slide"].post_proc.is_validated:
                # trigger validation of channels with small read
                _ = self.layers[session_id]["slide"].read_rect((0, 0), (100, 100))
            return jsonify(
                {
                    "channels": self.layers[session_id]["slide"].post_proc.color_dict,
                    "active": self.layers[session_id]["slide"].post_proc.channels,
                },
            )
        return jsonify({"channels": {}, "active": []})

    def set_channels(self: TileServer) -> str:
        """Set the channels of the slide."""
        session_id = self._get_session_id()
        if isinstance(self.layers[session_id]["slide"].post_proc, MultichannelToRGB):
            channels = json.loads(request.form["channels"])
            active = json.loads(request.form["active"])
            self.layers[session_id]["slide"].post_proc.color_dict = channels
            self.layers[session_id]["slide"].post_proc.channels = active
            self.layers[session_id]["slide"].post_proc.is_validated = False
        return "done"

    def set_enhance(self: TileServer) -> str:
        """Set the enhance factor of the slide."""
        session_id = self._get_session_id()
        enhance = json.loads(request.form["val"])
        if isinstance(self.layers[session_id]["slide"].post_proc, MultichannelToRGB):
            self.layers[session_id]["slide"].post_proc.enhance = enhance
        return "done"

    def sessions(self: TileServer) -> Response:
        """Retrieve a mapping of session keys to their corresponding slide file paths.

        Returns:
            Response:
                A JSON response containing a mapping of session keys
                and their respective slide file paths.

        """
        session_paths = {}

        for key, layer in self.layers.items():
            slide = layer.get("slide")

            if slide is None:
                continue

            file_path = slide.info.as_dict().get("file_path")

            if file_path is None:
                session_paths[key] = ""
                continue

            session_paths[key] = self._get_public_file_path(
                Path(file_path),
                "slide",
            )

        return jsonify(session_paths)

    @staticmethod
    def healthcheck() -> Response:
        """Simple health check endpoint to verify the server is running.

        Useful for load balancers or uptime monitoring tools to check
        if the service is operational.

        Returns:
            Response:
                A JSON response with status "OK" and HTTP status code 200.

        """
        return jsonify({"status": "OK"})

    @staticmethod
    def shutdown() -> None:
        """Shutdown the tileserver."""
        sys.exit()

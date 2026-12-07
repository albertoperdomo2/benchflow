"""Publish the same native GuideLLM figures as vector and raster files."""

import asyncio
import base64
from pathlib import Path
from tempfile import TemporaryDirectory

from plotly.graph_objects import Figure

from ..contracts import ValidationError


async def _write_figures(
    kaleido, figures: list[tuple[str, Figure]], stage: Path
) -> None:
    pages = []
    # The renderer uses the installed Plotly.js; these charts require no MathJax or CDN.
    page = kaleido.PageGenerator(mathjax=False)
    async with kaleido.Kaleido(page_generator=page) as renderer:
        for name, figure in figures:
            for extension in ("svg", "png", "pdf"):
                await renderer.write_fig(
                    figure,
                    path=stage / f"{name}.{extension}",
                    opts={"format": extension, "scale": 2 if extension == "png" else 1},
                )
            svg = base64.b64encode((stage / f"{name}.svg").read_bytes()).decode("ascii")
            pages.append(
                f'<section><img src="data:image/svg+xml;base64,{svg}"></section>'
            )

        # Embed the actual vector exports and print one chart per landscape page.
        document = """<!doctype html><meta charset="utf-8"><style>
            @page {size: landscape; margin: .35in}
            body {margin: 0} section {height: 7in; break-after: page}
            section:last-of-type {break-after: auto}
            img {display: block; width: 100%; height: 100%; object-fit: contain}
        </style>""" + "".join(pages)
        tab = await renderer.create_tab()
        tree = await tab.send_command("Page.getFrameTree")
        frame = tree["result"]["frameTree"]["frame"]["id"]
        await tab.send_command(
            "Page.setDocumentContent", {"frameId": frame, "html": document}
        )
        decoded = await tab.send_command(
            "Runtime.evaluate",
            {
                "expression": "Promise.all(Array.from(document.images, image => image.decode()))",
                "awaitPromise": True,
            },
        )
        if "exceptionDetails" in decoded["result"]:
            raise ValueError("the browser could not decode a rendered figure")
        book = await tab.send_command(
            "Page.printToPDF", {"printBackground": True, "preferCSSPageSize": True}
        )
        (stage / "figures.pdf").write_bytes(
            base64.b64decode(book["result"]["data"], validate=True)
        )


def export_figures(figures: list[tuple[str, Figure]], directory: Path) -> Path:
    if not figures:
        raise ValidationError(
            "No native GuideLLM measurements were available for static figures"
        )
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValidationError(f"Choose a directory for static figures: {directory}")
    try:
        import kaleido
    except ImportError as exc:
        raise ValidationError(
            "Static figures require the benchflow[figures] extra and a local Chrome or Chromium installation"
        ) from exc
    if not hasattr(kaleido, "PageGenerator"):
        raise ValidationError(
            "Install benchflow[figures] to obtain a compatible Kaleido renderer"
        )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bflow-figures-", dir=directory.parent) as tmp:
        stage = Path(tmp)
        try:
            asyncio.run(_write_figures(kaleido, figures, stage))
        except Exception as exc:
            raise ValidationError(
                f"Static figure export failed. Verify benchflow[figures] and local Chrome or Chromium: {exc}"
            ) from exc
        directory.mkdir(exist_ok=True)
        for file in sorted(stage.iterdir()):
            file.replace(directory / file.name)
    return directory / "figures.pdf"

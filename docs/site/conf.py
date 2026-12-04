"""Sphinx configuration for the public BenchFlow documentation."""

import click

project = "BenchFlow"
author = "BenchFlow contributors"
extensions = ["sphinx.ext.githubpages"]
html_theme = "sphinx_rtd_theme"
html_theme_options = {"navigation_depth": 3, "collapse_navigation": False}
html_title = "BenchFlow documentation"
html_static_path = ["_static"]
html_js_files = ["copy.js"]
html_css_files = ["benchflow.css"]
html_show_sourcelink = False
html_show_sphinx = False
html_copy_source = False
smartquotes = False


def command_reference(app, docname, source):
    if docname != "reference/cli":
        return
    from benchflow.cli import cli

    def pages(group, parent):
        lines = []
        for name in sorted(group.list_commands(parent)):
            command = group.get_command(parent, name)
            if command.hidden:
                continue
            with click.Context(
                command, info_name=name, parent=parent, terminal_width=88
            ) as ctx:
                heading = ctx.command_path
                lines.extend(
                    [
                        heading,
                        "=" * len(heading)
                        if parent.parent is None
                        else "-" * len(heading),
                        "",
                        ".. code-block:: text",
                        "",
                    ]
                )
                lines.extend(
                    "   " + line for line in command.get_help(ctx).splitlines()
                )
                lines.append("")
                if isinstance(command, click.Group):
                    lines.extend(pages(command, ctx))
        return lines

    with click.Context(cli, info_name="bflow") as root:
        source[0] += "\n" + "\n".join(pages(cli, root))


def setup(app):
    app.connect("source-read", command_reference)

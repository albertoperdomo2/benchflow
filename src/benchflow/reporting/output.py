from pathlib import Path

from ..contracts import ValidationError


def check_html_output(output: Path) -> None:
    if (
        output.suffix.lower() not in {".htm", ".html"}
        or output.is_dir()
        or output.is_symlink()
    ):
        raise ValidationError(f"Choose an HTML output file (.html or .htm): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

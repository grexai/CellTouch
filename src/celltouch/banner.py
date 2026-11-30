"""The CellTouch logo, printed by the command line (never on import).

Shown only on an interactive terminal, on stderr so piped output stays clean. 24-bit colour when the
terminal advertises it, plain text otherwise, one line when the window is narrower than the logo.
CELLTOUCH_NO_BANNER=1 turns it off, NO_COLOR (https://no-color.org) drops the colour.
"""

import os
import shutil
import sys
from importlib.resources import files

WIDTH = 102


def banner(stream=None):
    stream = stream or sys.stderr
    if os.environ.get("CELLTOUCH_NO_BANNER") or not getattr(stream, "isatty", lambda: False)():
        return
    from . import __version__
    if shutil.get_terminal_size((80, 24)).columns < WIDTH:
        print(f"CellTouch {__version__}  learning to separate touching nuclei in anisotropic 3D", file=stream)
        return
    colour = (not os.environ.get("NO_COLOR")
              and os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit"))
    try:
        art = (files("celltouch") / "assets" / ("logo.ansi" if colour else "logo.txt")).read_text("utf-8")
        indent = (files("celltouch") / "assets" / "logo.txt").read_text("utf-8").rstrip("\n").splitlines()[-1].find("$")
        print(art.rstrip("\n"), file=stream)
        print(" " * max(indent, 0) + f"v{__version__}\n", file=stream)
    except (OSError, UnicodeEncodeError):        # missing asset or a terminal that cannot show block glyphs
        print(f"CellTouch {__version__}", file=stream)

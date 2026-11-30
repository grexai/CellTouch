"""CellTouch: 3D nucleus instance segmentation that separates touching nuclei with a contact channel.

    from celltouch import CellTouch
    labels = CellTouch.from_pretrained("general").segment(image, voxel_size=(2.0, 0.144, 0.144))
"""

__version__ = "1.0.0.dev0"

from .api import CellTouch, Settings, segment  # noqa: E402

__all__ = ["CellTouch", "Settings", "segment", "__version__"]

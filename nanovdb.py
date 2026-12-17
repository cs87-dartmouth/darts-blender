"""Converts a float grid of an OpenVDB file (.vdb) into a NanoVDB file (.nvdb), the
format that darts reads.

Blender bundles the Python module of OpenVDB, but not that of NanoVDB. We read the grid
with `openvdb` and build the NanoVDB grid in numpy, in the memory layout of NanoVDB 32
that NanoVDB.h and PNanoVDB.h define. A NanoVDB file stores the grid in this layout,
after a header that describes it.

A NanoVDB grid is a GridData header, a TreeData header, a root node with a list of
tiles, and then the upper internal nodes (32^3 children each), the lower internal nodes
(16^3 children each) and the leaf nodes (8^3 voxels each), in breadth-first order. A
node refers to its children by their byte offsets from the node.

We read the grid in dense blocks of 128^3 voxels, one block per lower internal node,
skipping the blocks that hold only the background, and keep the leaves that contain a
value other than the background. A voxel is active if its value differs from the
background. A region that OpenVDB stores as an active tile therefore becomes leaves with
the tile's value.
"""

import struct
import zlib

import numpy as np

# the version of NanoVDB whose layout we write: major 32, minor 8, patch 0
VERSION = (32 << 21) | (8 << 10) | 0
MAGIC_NUMB = 0x304244566F6E614E  # "NanoVDB0"
MAGIC_GRID = 0x314244566F6E614E  # "NanoVDB1"
CODEC_ZIP = 1
GRID_TYPE_FLOAT = 1
GRID_CLASS_UNKNOWN, GRID_CLASS_FOG_VOLUME = 0, 2
# GridFlags: HasBBox, HasMinMax, HasAverage, HasStdDeviation and IsBreadthFirst
GRID_FLAGS = 2 | 4 | 8 | 16 | 32
# the flag of a node that contains active values
NODE_HAS_BBOX = 2
MAX_NAME_SIZE = 256

GRID_SIZE, TREE_SIZE, ROOT_SIZE, TILE_SIZE = 672, 64, 64, 32

# The structures of a float grid, with the byte offsets of PNanoVDB.h. The table of an
# internal node holds, for each child, either the byte offset of the child node or a
# tile value in the low 4 bytes.
STATS = (("min", "<f4"), ("max", "<f4"), ("ave", "<f4"), ("std", "<f4"))


def node_dtype(fields, offsets, itemsize):
    return np.dtype(
        {
            "names": [name for name, _ in fields],
            "formats": [fmt for _, fmt in fields],
            "offsets": offsets,
            "itemsize": itemsize,
        }
    )


ROOT = node_dtype(
    [("bbox", ("<i4", 6)), ("table_size", "<u4"), ("background", "<f4"), *STATS],
    [0, 24, 28, 32, 36, 40, 44],
    64,
)
TILE = node_dtype(
    [("key", "<u8"), ("child", "<i8"), ("state", "<u4"), ("value", "<f4")],
    [0, 8, 16, 20],
    TILE_SIZE,
)
UPPER = node_dtype(
    [
        ("bbox", ("<i4", 6)),
        ("flags", "<u8"),
        ("value_mask", ("u1", 4096)),
        ("child_mask", ("u1", 4096)),
        *STATS,
        ("table", ("<i8", 32768)),
    ],
    [0, 24, 32, 4128, 8224, 8228, 8232, 8236, 8256],
    270400,
)
LOWER = node_dtype(
    [
        ("bbox", ("<i4", 6)),
        ("flags", "<u8"),
        ("value_mask", ("u1", 512)),
        ("child_mask", ("u1", 512)),
        *STATS,
        ("table", ("<i8", 4096)),
    ],
    [0, 24, 32, 544, 1056, 1060, 1064, 1068, 1088],
    33856,
)
LEAF = node_dtype(
    [
        ("bbox_min", ("<i4", 3)),
        ("bbox_dif", ("u1", 3)),
        ("flags", "u1"),
        ("value_mask", ("u1", 64)),
        *STATS,
        ("values", ("<f4", 512)),
    ],
    [0, 12, 15, 16, 80, 84, 88, 92, 96],
    2144,
)
FILE_HEADER = struct.Struct("<QIHH")
# FileMetaData: gridSize, fileSize, nameKey, voxelCount, gridType, gridClass, worldBBox,
# indexBBox, voxelSize, nameSize, nodeCount[4], tileCount[3], codec, padding and version
FILE_META = struct.Struct("<QQQQII6d6i3dI4I3IHHI")


def import_openvdb():
    """Returns Blender's OpenVDB module, which older versions of Blender name pyopenvdb,
    or None."""
    try:
        import openvdb

        return openvdb
    except ImportError:
        try:
            import pyopenvdb

            return pyopenvdb
        except ImportError:
            return None


def aligned_range(lo, hi, size):
    """Returns the origins of the cells of `size` along an axis that overlap [lo, hi]."""
    return range(lo & ~(size - 1), (hi & ~(size - 1)) + 1, size)


def blocks(grid):
    """Returns the origins of the blocks of 128^3 voxels of `grid` that may hold values
    other than the background.

    The accessor's getValueDepth() gives the level of the tree that stores a value: -1
    for the background of the root node, 0 for a tile of the root node, 1 for a tile of
    an upper internal node, which covers a block, and 2 or 3 for a lower internal node.
    """
    accessor = grid.getConstAccessor()
    background = grid.background
    lo, hi = grid.evalActiveVoxelBoundingBox()
    origins = []
    for ux in aligned_range(lo[0], hi[0], 4096):
        for uy in aligned_range(lo[1], hi[1], 4096):
            for uz in aligned_range(lo[2], hi[2], 4096):
                if (
                    accessor.getValueDepth((ux, uy, uz)) <= 0
                    and accessor.getValue((ux, uy, uz)) == background
                ):
                    continue
                for x in aligned_range(max(lo[0], ux), min(hi[0], ux + 4095), 128):
                    for y in aligned_range(max(lo[1], uy), min(hi[1], uy + 4095), 128):
                        for z in aligned_range(
                            max(lo[2], uz), min(hi[2], uz + 4095), 128
                        ):
                            if (
                                accessor.getValueDepth((x, y, z)) == 1
                                and accessor.getValue((x, y, z)) == background
                            ):
                                continue
                            origins.append((x, y, z))
    return origins


def read_leaves(grid):
    """Returns the origins (n x 3) and values (n x 512, in NanoVDB's voxel order) of the
    leaves of `grid` that contain a value other than the background, grouped by lower
    internal node."""
    background = np.float32(grid.background)
    block = np.empty((128, 128, 128), np.float32)
    # the coordinates of the leaves of a block, relative to the block's origin, in the
    # order of the reshape below
    offsets = np.stack(np.meshgrid(*[np.arange(0, 128, 8)] * 3, indexing="ij"), -1)
    offsets = offsets.reshape(-1, 3)
    origins, values = [], []
    for origin in blocks(grid):
        grid.copyToArray(block, origin)
        # NanoVDB stores the voxel (i, j, k) of a leaf at index 64 i + 8 j + k
        leaves = block.reshape(16, 8, 16, 8, 16, 8).transpose(0, 2, 4, 1, 3, 5)
        leaves = leaves.reshape(4096, 512)
        keep = np.flatnonzero((leaves != background).any(axis=1))
        if len(keep):
            origins.append(offsets[keep] + origin)
            values.append(leaves[keep])
    if not origins:
        raise ValueError(f"The grid '{grid.name}' doesn't have active voxels")
    return np.concatenate(origins).astype(np.int32), np.concatenate(values)


def child_index(origins, log2dim, child_total):
    """Returns the index in the table of its parent of each child node with the given
    origins."""
    i = (origins & ((1 << (log2dim + child_total)) - 1)) >> child_total
    return (i[:, 0] << (2 * log2dim)) | (i[:, 1] << log2dim) | i[:, 2]


def group_stats(starts, count, total, sumsq, vmin, vmax, bbox_min, bbox_max):
    """Combines the statistics of consecutive children into those of their parents,
    whose first children are at `starts`."""
    count = np.add.reduceat(count, starts)
    total = np.add.reduceat(total, starts)
    sumsq = np.add.reduceat(sumsq, starts)
    vmin = np.minimum.reduceat(vmin, starts)
    vmax = np.maximum.reduceat(vmax, starts)
    bbox_min = np.minimum.reduceat(bbox_min, starts)
    bbox_max = np.maximum.reduceat(bbox_max, starts)
    return count, total, sumsq, vmin, vmax, bbox_min, bbox_max


def set_stats(nodes, count, total, sumsq, vmin, vmax):
    mean = total / count
    nodes["min"], nodes["max"], nodes["ave"] = vmin, vmax, mean
    nodes["std"] = np.sqrt(np.maximum(sumsq / count - mean * mean, 0.0))


def build_grid(
    name, origins, values, background, index_to_world, translation, grid_class
):
    """Returns the bytes of a NanoVDB float grid with the given leaves.
    `index_to_world` (3 x 3) and `translation` map the index space of the grid to its
    world space."""
    # sort the lower internal nodes by upper node and by their index in it, which keeps
    # the leaves of a lower node together and in the order of their index in it
    lower_origins, leaf_lower = np.unique(origins & ~127, axis=0, return_inverse=True)
    upper_origins, lower_upper = np.unique(
        lower_origins & ~4095, axis=0, return_inverse=True
    )
    leaf_lower, lower_upper = leaf_lower.ravel(), lower_upper.ravel()
    lower_order = np.lexsort((child_index(lower_origins, 5, 7), lower_upper))
    rank = np.empty_like(lower_order)
    rank[lower_order] = np.arange(len(lower_order))
    leaf_order = np.lexsort((child_index(origins, 4, 3), rank[leaf_lower]))
    origins, values = origins[leaf_order], values[leaf_order]
    leaf_lower = rank[leaf_lower[leaf_order]]
    lower_origins, lower_upper = lower_origins[lower_order], lower_upper[lower_order]
    num_leaves, num_lowers = len(origins), len(lower_origins)
    num_uppers = len(upper_origins)

    # the byte offsets of the parts of the grid
    root_offset = GRID_SIZE + TREE_SIZE
    upper_offset = root_offset + ROOT_SIZE + TILE_SIZE * num_uppers
    lower_offset = upper_offset + UPPER.itemsize * num_uppers
    leaf_offset = lower_offset + LOWER.itemsize * num_lowers
    grid_size = leaf_offset + LEAF.itemsize * num_leaves
    data = np.zeros(grid_size, np.uint8)

    # leaves
    leaves = data[leaf_offset:].view(LEAF)
    active = values != background
    leaves["values"] = values
    leaves["value_mask"] = np.packbits(active, axis=1, bitorder="little")
    leaves["flags"] = NODE_HAS_BBOX
    voxels = active.reshape(-1, 8, 8, 8)
    bbox_min = np.empty((num_leaves, 3), np.int32)
    bbox_max = np.empty_like(bbox_min)
    for axis in range(3):
        along = voxels.any(axis=tuple(a + 1 for a in range(3) if a != axis))
        bbox_min[:, axis] = along.argmax(axis=1)
        bbox_max[:, axis] = 7 - along[:, ::-1].argmax(axis=1)
    leaves["bbox_min"] = origins + bbox_min
    leaves["bbox_dif"] = bbox_max - bbox_min
    bbox_min, bbox_max = origins + bbox_min, origins + bbox_max
    count = active.sum(axis=1).astype(np.float64)
    active_values = np.where(active, values, 0).astype(np.float64)
    total = active_values.sum(axis=1)
    sumsq = (active_values * active_values).sum(axis=1)
    vmin = np.where(active, values, np.inf).min(axis=1)
    vmax = np.where(active, values, -np.inf).max(axis=1)
    set_stats(leaves, count, total, sumsq, vmin, vmax)
    stats = (count, total, sumsq, vmin, vmax, bbox_min, bbox_max)

    # the internal nodes, from the bottom up
    background_bits = np.int64(np.array(background, np.float32).view(np.uint32))
    levels = (
        (LOWER, lower_offset, LEAF, leaf_offset, origins, leaf_lower, 4),
        (UPPER, upper_offset, LOWER, lower_offset, lower_origins, lower_upper, 5),
    )
    child_total = 3  # log2 of the number of voxels along each axis of a child
    for dtype, offset, child, first_child, child_origins, parents, log2dim in levels:
        nodes = data[offset:first_child].view(dtype)
        starts = np.flatnonzero(np.diff(parents, prepend=-1))
        stats = group_stats(starts, *stats)
        nodes["bbox"] = np.concatenate(stats[5:], axis=1)
        nodes["flags"] = NODE_HAS_BBOX
        set_stats(nodes, *stats[:5])
        index = child_index(child_origins, log2dim, child_total)
        mask = np.zeros((len(nodes), 1 << (3 * log2dim)), bool)
        mask[parents, index] = True
        nodes["child_mask"] = np.packbits(mask, axis=1, bitorder="little")
        nodes["table"] = background_bits
        children = first_child + child.itemsize * np.arange(len(parents))
        parent = offset + dtype.itemsize * parents
        nodes["table"][parents, index] = children - parent
        child_total += log2dim

    # the root node and its tiles, one for each upper node
    starts = np.zeros(1, np.int64)
    count, total, sumsq, vmin, vmax, bbox_min, bbox_max = group_stats(starts, *stats)
    root = data[root_offset : root_offset + ROOT_SIZE].view(ROOT)
    root["bbox"] = np.concatenate((bbox_min, bbox_max), axis=1)
    root["table_size"] = num_uppers
    root["background"] = background
    set_stats(root, count, total, sumsq, vmin, vmax)
    tiles = data[root_offset + ROOT_SIZE : upper_offset].view(TILE)
    key = upper_origins.astype(np.uint32).astype(np.uint64) >> 12
    tiles["key"] = key[:, 2] | (key[:, 1] << 21) | (key[:, 0] << 42)
    uppers = upper_offset + UPPER.itemsize * np.arange(num_uppers, dtype=np.int64)
    tiles["child"] = uppers - root_offset

    # the tree: the byte offsets of the first leaf, lower node, upper node and root
    # node, the node counts, the tile counts and the voxel count
    voxel_count = int(count[0])
    first_nodes = (leaf_offset, lower_offset, upper_offset, root_offset)
    struct.pack_into(
        "<4q3I3IQ",
        data,
        GRID_SIZE,
        *(offset - GRID_SIZE for offset in first_nodes),
        *(num_leaves, num_lowers, num_uppers),
        *(0, 0, 0),
        voxel_count,
    )

    # the grid: its map from index space to world space is
    # x -> index_to_world x + translation
    index_bbox = np.concatenate((bbox_min[0], bbox_max[0]))
    corners = np.meshgrid(*zip(bbox_min[0], bbox_max[0] + 1), indexing="ij")
    corners = np.array(corners).reshape(3, -1)
    world = index_to_world @ corners + translation[:, None]
    world_bbox = np.concatenate((world.min(axis=1), world.max(axis=1)))
    world_to_index = np.linalg.inv(index_to_world)
    voxel_size = index_to_world @ np.ones(3)
    name_bytes = name.encode()
    if len(name_bytes) >= MAX_NAME_SIZE:
        raise ValueError(
            f"The grid name '{name}' is longer than {MAX_NAME_SIZE - 1} characters"
        )
    # magic, checksum (disabled), version, flags, grid index, grid count, grid size and
    # name
    struct.pack_into(
        "<QQIIIIQ256s",
        data,
        0,
        *(MAGIC_NUMB, 2**64 - 1, VERSION, GRID_FLAGS, 0, 1, grid_size, name_bytes),
    )
    # the map, in single and double precision
    map_values = (*index_to_world.ravel(), *world_to_index.ravel(), *translation, 1.0)
    struct.pack_into("<9f9f3ff9d9d3dd", data, 296, *map_values, *map_values)
    # world bbox, voxel size, grid class, grid type, blind data offset and count, and
    # the second magic number
    struct.pack_into(
        "<6d3dIIqIIQQ",
        data,
        560,
        *world_bbox,
        *voxel_size,
        *(grid_class, GRID_TYPE_FLOAT, grid_size, 0, 0, 0, MAGIC_GRID),
    )
    meta = dict(
        voxel_count=voxel_count,
        grid_class=grid_class,
        world_bbox=world_bbox,
        index_bbox=index_bbox,
        voxel_size=voxel_size,
        node_count=(num_leaves, num_lowers, num_uppers, 1),
    )
    return data.tobytes(), meta


def write_file(path, name, grid, meta):
    """Writes a NanoVDB file with the grid `name`, compressed with zlib."""
    compressed = zlib.compress(grid)
    file_size = 8 + len(compressed)
    name_bytes = name.encode() + b"\0"
    with open(path, "wb") as f:
        f.write(FILE_HEADER.pack(MAGIC_NUMB, VERSION, 1, CODEC_ZIP))
        f.write(
            FILE_META.pack(
                *(len(grid), file_size, 0, meta["voxel_count"]),
                *(GRID_TYPE_FLOAT, meta["grid_class"]),
                *meta["world_bbox"],
                *meta["index_bbox"],
                *meta["voxel_size"],
                len(name_bytes),
                *meta["node_count"],
                *(0, 0, 0),
                *(CODEC_ZIP, 0, VERSION),
            )
        )
        f.write(name_bytes)
        f.write(struct.pack("<Q", len(compressed)))
        f.write(compressed)


def convert(openvdb, vdb_path, nvdb_path, grid_name):
    """Writes the float grid `grid_name` of the OpenVDB file `vdb_path` into the
    NanoVDB file `nvdb_path`. Raises ValueError if the file doesn't have such a grid or
    the grid can't be converted."""
    names = [g.name for g in openvdb.readAllGridMetadata(vdb_path)]
    if grid_name not in names:
        raise ValueError(
            f"'{vdb_path}' doesn't have a grid named '{grid_name}' "
            f"(it has {', '.join(names)})"
        )
    grid = openvdb.read(vdb_path, grid_name)
    if not isinstance(grid, openvdb.FloatGrid):
        raise ValueError(
            f"The grid '{grid_name}' is a {type(grid).__name__}, "
            "but darts reads only float grids"
        )
    if grid.gridClass == openvdb.GridClass.LEVEL_SET:
        raise ValueError(
            f"The grid '{grid_name}' is a level set, but darts reads only fog volumes"
        )
    if not grid.transform.isLinear:
        raise ValueError(
            f"The grid '{grid_name}' has a frustum transform, "
            "which NanoVDB doesn't support"
        )
    origin = np.array(grid.transform.indexToWorld((0, 0, 0)))
    index_to_world = np.stack(
        [
            np.array(grid.transform.indexToWorld(axis)) - origin
            for axis in np.eye(3, dtype=int).tolist()
        ],
        axis=1,
    )
    grid_class = (
        GRID_CLASS_FOG_VOLUME
        if grid.gridClass == openvdb.GridClass.FOG_VOLUME
        else GRID_CLASS_UNKNOWN
    )
    origins, values = read_leaves(grid)
    data, meta = build_grid(
        grid_name,
        origins,
        values,
        np.float32(grid.background),
        index_to_world,
        origin,
        grid_class,
    )
    write_file(nvdb_path, grid_name, data, meta)

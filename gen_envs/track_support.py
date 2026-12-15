## rctrl

import pickle
from glob import glob
import os, sys, shutil
from pathlib import Path
from functools import lru_cache
from collections import defaultdict, namedtuple
from tempfile import TemporaryDirectory

import numpy as np
from copy import copy

import dill
from paths import SlurmTqdm as tqdm

from .track_io import load_track, save_track
from .collisions import get_collisions
from .openrct2.segments import SEGMENTS
from paths import *

EntranceExit = namedtuple('EntranceExit', ['type', 'pt', 'direction'])

DIRS = {
    (-1, 0): 1,
    (0, 1):  0,
    (1, 0):  3,
    (0, -1): 2,
}

def copy_td6_to_tracks_folder(dry_run=False):
    def normalize_name(stem: str, ignore_case: bool = False, dash_ellipsis_as_space: bool = False) -> str:
        s = stem
        if dash_ellipsis_as_space:
            s = s.replace("-...-", " ")          # treat -...- as a single space
        s = " ".join(s.split())                  # collapse whitespace + trim
        if ignore_case:
            s = s.lower()
        return s

    def index_td6(td6_root: Path, ignore_case: bool = False) -> dict[str, list[Path]]:
        """Build an index: base name (stem) -> list of .td6 Paths found under td6_root."""
        index = defaultdict(list)
        for p in td6_root.rglob("*"):
            if p.is_file() and p.suffix.lower() == ".td6":
                key = normalize_name(p.stem, ignore_case=ignore_case, dash_ellipsis_as_space=True)
                index[key].append(p)
        return index

    td9_dir = Path("/Users/jcampbell/Projects/Research/tracknet/journal_wooden_rc_td9_filtered_col")
    td6_root = Path("/Users/jcampbell/Projects/Research/tracknet/track_rips")
    dest_dir = Path("/Users/jcampbell/Projects/Research/park_gen/pathrl/tracks")

    if not td9_dir.is_dir():
        print(f"ERROR: td9-dir is not a directory: {td9_dir}", file=sys.stderr)
        return 2
    if not td6_root.is_dir():
        print(f"ERROR: td6-root is not a directory: {td6_root}", file=sys.stderr)
        return 2
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"Indexing .td6 files under: {td6_root}")
    index = index_td6(td6_root, ignore_case=True)
    print(f"Indexed {sum(len(v) for v in index.values())} .td6 files "
          f"across {len(index)} unique base names.")

    td9_files = sorted(td9_dir.glob("*.td9"))
    print(f"Found {len(td9_files)} .td9 files in {td9_dir}")

    copied = 0
    skipped_exists = 0
    missing = []
    duplicates = []

    for td9 in td9_files:
        stem = td9.stem
        key = stem.lower()
        matches = index.get(key, [])

        if not matches:
            missing.append(td9.name)
            continue

        #if len(matches) > 1:
        #    duplicates.append((td9.name, [str(m) for m in matches]))
        #    continue

        # Choose one deterministically: prefer the shortest path length, then lexicographic
        match = sorted(matches, key=lambda p: (len(p.parts), str(p)))[0]

        dest_name = match.name.replace("-...-", " ")
        dest_path = dest_dir / dest_name
        if dest_path.exists():
            print(f"[skip exists] {dest_path}")
            skipped_exists += 1
            continue

        if dry_run:
            print(f"[dry-run] copy {match} -> {dest_path}")
        else:
            shutil.copy2(match, dest_path)
            print(f"[copied]   {match} -> {dest_path}")
            copied += 1

    # Summary
    print("\nSummary")
    print("-------")
    print(f".td9 files scanned: {len(td9_files)}")
    print(f"Copied:             {copied}")
    print(f"Skipped (exists):   {skipped_exists}")
    print(f"Missing .td6:       {len(missing)}")
    if missing:
        for name in missing:
            print(f"  - {name}")
    #print(f"Duplicates:         {len(duplicates)}")
    #if duplicates:
    #    for name, paths in duplicates:
    #        print(f"  - {name}:")
    #        for p in paths:
    #            print(f"      * {p}")


def _td6_files_by_name(track_dir):
    td6_files = defaultdict(list)
    for path in sorted(Path(track_dir).iterdir()):
        if not path.is_file() or path.suffix.casefold() != ".td6":
            continue
        filename_key = path.name.casefold()
        td6_files[filename_key].append(path)
    return td6_files


def _find_td6_file(td6_files, filename):
    matching_paths = td6_files.get(filename.casefold(), ())
    for path in matching_paths:
        if path.name == filename:
            return path
    if matching_paths:
        return matching_paths[0]
    return None


def _normalize_cached_td6_filepaths(tracks, track_dir):
    td6_files = _td6_files_by_name(track_dir)
    for ride_tracks in tracks.values():
        for track in ride_tracks:
            filename = Path(track.td6_filepath).name
            matching_path = _find_td6_file(td6_files, filename)
            if matching_path is not None:
                track.td6_filepath = str(matching_path)
    return tracks

def load_tracks(track_dir, filter=False, ride_type=None):
    """
    Load default tracks from the OpenRCT2 track dataset.
    Returns a list of loaded tracks.
    """
    track_files = glob(f"{track_dir}/*.td9")
    #print("Num tracks:", len(track_files))
    
    tracks = defaultdict(list)
    td6_files = _td6_files_by_name(Path(BASE_DIR) / "tracks")
    for path in tqdm(track_files):
        if ride_type is None:
            ride_type_name = path.split('/')[-1].split('.')[0]
        else:
            ride_type_name = ride_type
        #print("Loading track:", ride_type, path)
        track = load_track(path, check_ride_type=False)
        #print(track.__dict__)
        stem = path.split('/')[-1].split('.')[0]

        td6_path = _find_td6_file(td6_files, f"{stem}.td6")
        if td6_path is None:
            continue
        track.td6_filepath = str(td6_path)

        if track is None:
            print(f"Failed to load track: {path}")
            continue

        if filter:
            #if 'STATION' not in SEGMENTS[track.elements[0][0]] and 'STATION' not in SEGMENTS[track.elements[-1][0]]:
            #    continue
            if track.intensity > 2 * track.excitement or track.excitement < 4 or track.intensity > 9:
                continue
            if track.num_coords > 300:
                continue

        # get the pt dicts, if we can't load file
        pt_dict_file = path.replace('.td9', '_pt_dicts.dill')
        if os.path.exists(pt_dict_file):
            with open(pt_dict_file, 'rb') as f:
                pt_dicts = dill.load(f)
        else:
            cc, col_data, pt_dicts = get_collisions(track.elements, verbose=False)
            if filter and cc > 0: 
                continue
            with open(pt_dict_file, 'wb') as f:
                dill.dump(pt_dicts, f)

        # get better entrance positions?
        # 'entrances': [<64, -32, 0>, 0, <64, 0, 0>, 128], 
        if type(ride_type) is str and 'ROLLER_COASTER' in ride_type:
            # get the first two stations.
            #if 'STATION' not in SEGMENTS[track.elements[0][0]] and 'STATION' not in SEGMENTS[track.elements[-1][0]]:
            #    continue

            def rotate_until_station(track, pt_dicts):
                """
                Rotate track.elements and pt_dicts so that the first element whose type maps
                to a SEGMENTS entry containing 'STATION' becomes index 0. Order is preserved.
                If no station is present, lists are left unchanged.
                """
                elems = track.elements
                n = len(elems)
                if n == 0:
                    return

                # Find index of the first station piece (by element[0] lookup in SEGMENTS)
                station_idx = None
                for i, el in enumerate(elems):
                    try:
                        if 'STATION' in SEGMENTS[el[0]]:
                            station_idx = i
                            break
                    except Exception:
                        # Missing key or unexpected structure; skip
                        continue

                if station_idx is None or station_idx == 0:
                    # No station, or already at start: nothing to do
                    return

                # Rotate both lists so station_idx becomes 0 (stable order, wraparound)
                track.elements = elems[station_idx:] + elems[:station_idx]
                pt_dicts[:]     = pt_dicts[station_idx:] + pt_dicts[:station_idx]

            rotate_until_station(track, pt_dicts)

            delta_x = max([pt['pt'].x for pt in pt_dicts]) - min([pt['pt'].x for pt in pt_dicts])
            delta_y = max([pt['pt'].y for pt in pt_dicts]) - min([pt['pt'].y for pt in pt_dicts])
            if delta_x > 40 or delta_y > 40:
                #print("Skipping large track:", delta_x, delta_y)
                continue

        #print("Pieces:", ",".join([SEGMENTS[elmt[0]] for elmt in trsack.elements]))

        first_point = pt_dicts[0]['pt']
        second_point = pt_dicts[1]['pt']

        sign = lambda v: (v > 0) - (v < 0)
        has_entrance, has_exit = False, False
        for e, elmt in enumerate(track.entrances):
            if bool(elmt.direction >> 7): # exit
                #print("Exit", elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z, elmt.direction)
                track.exit = EntranceExit('exit', (elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z), elmt.direction & 0x7F)
                # get indicator delta between exit and origin (first track coordinate)
                track.exit_delta = ((elmt.pt.y - first_point.y)//32, (elmt.pt.x - first_point.x)//32)
                # turn into indicator (-1, 0, or 1)
                track.exit_delta = (sign(track.exit_delta[0]), sign(track.exit_delta[1]))
                #print("Exit delta:", track.exit_delta)
                has_exit = True
            else: # entrance
                #print("Found entrance:", elmt)
                #print("Entrance", elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z, elmt.direction)
                track.entrance = EntranceExit('entrance', (elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z), elmt.direction & 0x7F)
                track.entrance_delta = ((elmt.pt.y - first_point.y)//32, (elmt.pt.x - first_point.x)//32)
                track.entrance_delta = (sign(track.entrance_delta[0]), sign(track.entrance_delta[1]))
                #print("Entrance delta:", track.entrance_delta)
                has_entrance = True
        
        #if int(has_exit) + int(has_entrance) == 1:
        #    print("Warning: only one of entrance/exit found for track:", path, "has_entrance:", has_entrance, "has_exit:", has_exit)
        #    continue

        if not has_exit or not has_entrance:
            # must create.
            def sign(x): return (x > 0) - (x < 0)

            # 1) Collect station tiles (in track order)
            station_idxs = [i for i, piece in enumerate(track.elements) if "STATION" in SEGMENTS[piece[0]]]
            station_pts = [pt_dicts[i]["pt"] for i in station_idxs]
            if len(station_pts) < 2:
                continue #raise RuntimeError("Need at least two station tiles.")

            # 2) Determine station axis (along) from the first two station tiles
            p0, p1 = station_pts[0], station_pts[1]
            dy, dx = sign(p1.y - p0.y), sign(p1.x - p0.x)
            along = (dy, 0) if abs(dy) >= abs(dx) else (0, dx)
            if along == (0, 0):
                # extremely degenerate fallback (shouldn't happen)
                along = (0, 1)

            # Consistent "one side" perpendicular to station axis (right-hand rule)
            perp = (0, along[0]) if along[0] != 0 else (along[1], 0)

            # 3) Build an occupancy set at z+5 (so we can test if entrance/exit tile is free)
            #    Assumes pt_dicts[j]["pt"].z gives the z of each track tile.
            occupied = {(pd["pt"].y, pd["pt"].x, pd["pt"].z) for pd in pt_dicts}
            base_z = station_pts[0].z

            # Require a clear vertical column from base_z-5 to base_z+5 (inclusive)
            CLEARANCE_DZ = range(-5, 6)  # step=1; adjust if your z grid uses a different step

            def is_clear_column(y, x, base_z):
                return all((y, x, base_z + dz) not in occupied for dz in CLEARANCE_DZ)

            # 4) Candidate positions on the chosen side, filtered by being free at z+5
            cand_by_idx = {}
            for idx, sp in zip(station_idxs, station_pts):
                y1, x1 = sp.y + perp[0], sp.x + perp[1]           # 1 tile from station
                y2, x2 = y1 + perp[0], x1 + perp[1]               # 2 tiles from station (in front of y1,x1)
                if is_clear_column(y1, x1, base_z) and is_clear_column(y2, x2, base_z):
                    cand_by_idx[idx] = (y1, x1, base_z)
            
            # If we didn't find two free spots on this side, try the opposite side
            if len(cand_by_idx) < 2:
                opp = (-perp[0], -perp[1])
                tmp_by_idx = {}
                for idx, sp in zip(station_idxs, station_pts):
                    y1, x1 = sp.y + opp[0], sp.x + opp[1]             # 1 tile from station
                    y2, x2 = y1 + opp[0], x1 + opp[1]                 # 2 tiles from station (in front of y1,x1)
                    if is_clear_column(y1, x1, base_z) and is_clear_column(y2, x2, base_z):
                        tmp_by_idx[idx] = (y1, x1, base_z)
                if len(tmp_by_idx) >= 2:
                    cand_by_idx = tmp_by_idx
                    perp = opp  # we switched sides

            if len(cand_by_idx) < 2:
                continue #raise RuntimeError(f"Found only {len(cand_by_idx)} free entrance/exit positions adjacent to the station.")

            # 5) Pick two: first and last along the platform (by track order)
            free_idxs_sorted = sorted(cand_by_idx.keys())
            entrance_tile = cand_by_idx[free_idxs_sorted[0]]
            exit_tile     = cand_by_idx[free_idxs_sorted[-1]]

            # --- NEW: Always mirror the exit across the entrance along the station axis ---
            ey, ex, ez = entrance_tile
            xy, xx, xz = exit_tile
            ay, ax     = along  # unit step (+/-1,0) or (0,+/-1) along the platform

            # Signed offset of exit from entrance along the station axis
            k = (xy - ey) * ay + (xx - ex) * ax

            # Flip side: make exit the same distance on the other side of the entrance
            #exit_tile = (ey - k * ay, ex - k * ax, xz)
            # --- END NEW ---

            # Set both to face the track (same perpendicular side)
            track.entrance_delta = perp
            entrance_dir = DIRS[track.entrance_delta]
            track.entrance = EntranceExit(
                "entrance",
                (entrance_tile[0], entrance_tile[1], entrance_tile[2]),  # tile coords
                entrance_dir
            )

            track.exit_delta = perp
            exit_dir = DIRS[track.exit_delta]
            track.exit = EntranceExit(
                "exit",
                (exit_tile[0], exit_tile[1], exit_tile[2]),              # tile coords
                exit_dir
            )

        if track.exit_delta[0] != 0 and track.exit_delta[0] == track.entrance_delta[0]:
            track.e_delta = (track.exit_delta[0], 0)
        elif track.exit_delta[1] != 0 and track.exit_delta[1] == track.entrance_delta[1]:
            track.e_delta = (0, track.exit_delta[1])
        #print("E delta:", track.e_delta)
        
        coords = []
        for pt_dict in pt_dicts:
            coords.append((pt_dict['pt'].y, pt_dict['pt'].x, pt_dict['pt'].z))
        track.coords = coords
        path = save_track(track, track_dir=BASE_DIR+'/tracks', run_collisions=False, with_entrances=False)
        track.td9_filepath = path

        tracks["RIDE_TYPE_" + ride_type_name].append(track)
        #print("VALID")
        #input()
    
    return tracks

def load_default_tracks():
    if not os.path.exists('default_tracks.dill'):
        track_dir = "./tracks"
        tracks = load_tracks(track_dir)
        with open('default_tracks.dill', 'wb') as f:
            dill.dump(tracks, f)
    else:
        tracks = dill.load(open('default_tracks.dill', 'rb'))
    return _normalize_cached_td6_filepaths(
        tracks, Path(BASE_DIR) / "tracks"
    )

def load_rollercoasters():
    cache_path = Path('rollercoaster_tracks.dill')
    save_cache = not cache_path.exists()
    if save_cache:
        track_dir = "/Users/jcampbell/Projects/Research/tracknet/journal_wooden_rc_td9_filtered_col"
        tracks = load_tracks(track_dir, filter=True, ride_type='WOODEN_ROLLER_COASTER')
    else:
        with cache_path.open('rb') as f:
            tracks = dill.load(f)

    for ride_tracks in tracks.values():
        for track in ride_tracks:
            if 'layout' not in vars(track):
                save_cache = True
            # Access materializes missing layouts. Dill restores arrays as writable.
            track.layout[0].flags.writeable = False

    if save_cache:
        with TemporaryDirectory(dir=cache_path.parent) as directory:
            temporary = Path(directory) / cache_path.name
            with temporary.open('wb') as f:
                dill.dump(tracks, f)
            temporary.replace(cache_path)
    return _normalize_cached_td6_filepaths(
        tracks, Path(BASE_DIR) / "tracks"
    )

#copy_td6_to_tracks_folder(dry_run=False)

DEFAULT_TRACKS = load_default_tracks()
#print("Loaded premade track types:", [(k, len(v)) for k, v in DEFAULT_TRACKS.items()])

ROLLERCOASTER_TRACKS = load_rollercoasters()
#print("Loaded rollercoaster track types:", [(k, len(v)) for k, v in ROLLERCOASTER_TRACKS.items()])

DEFAULT_TRACKS.update(ROLLERCOASTER_TRACKS)

def _xy_extent(coords) -> tuple[int, int]:
    """Return (height_y, width_x) of the axis-aligned bbox over y/x."""
    ys = [int(y) for (y, _, _) in coords]
    xs = [int(x) for (_, x, _) in coords]
    h = (max(ys) - min(ys) + 1) if ys else 0
    w = (max(xs) - min(xs) + 1) if xs else 0
    return h, w

def _fits_either_orientation(h: int, w: int, size_y: int, size_x: int) -> bool:
    """Check if (h, w) fits grid as-is or swapped (90° rotation)."""
    return (w <= size_y and h <= size_x) #(h <= size_y and w <= size_x) #or 

def _filter_tracks_that_fit(tracks, size_y: int, size_x: int):
    """
    Keep tracks whose y/x footprint fits within (size_y, size_x) in some 0/90° orientation.
    Returns the original Track objects (not rotated).
    """
    out = []
    for t in tracks:
        h, w = _xy_extent(t.coords)
        if _fits_either_orientation(h, w, size_y, size_x):
            out.append(t)
    return out

@lru_cache(maxsize=128)
def get_tracks_for_type_for_parksize(ride_data, map_size_y, map_size_x):
    if ride_data.category == 'rollercoaster':
        if os.path.exists(f'{BASE_DIR}/bad_tracks.pkl'):
            with open(f'{BASE_DIR}/bad_tracks.pkl', 'rb') as f:
                bad_tracks = pickle.load(f)
        else:
            bad_tracks = []
            if not is_nibi():
                with open(f'{BASE_DIR}/bad_tracks.pkl', 'wb') as f:
                    pickle.dump(bad_tracks, f)
        bad_tracks = list(set(bad_tracks))
        tracks = DEFAULT_TRACKS[ride_data.name]
        bad_track_names = {
            Path(path).name.casefold() for path in bad_tracks
        }
        tracks = [
            track
            for track in tracks
            if Path(track.td6_filepath).name.casefold()
            not in bad_track_names
        ]
        tracks = _filter_tracks_that_fit(tracks, map_size_y, map_size_x)
        if tracks is None:
            raise ValueError(f"No tracks for ride {ride_data.name}")
    else:
        tracks = DEFAULT_TRACKS[ride_data.name]
        if tracks is None:
            raise ValueError(f"No tracks for ride {ride_data.name}")
    
    for track in tracks:
        assert os.path.exists(track.td6_filepath), f"Track path does not exist: {track.td6_filepath}"
        if "'" in track.td6_filepath:
            track_path_new = track.td6_filepath.replace("'", "")
            if not os.path.exists(track_path_new):
                shutil.copy(track.td6_filepath, track_path_new)
            track.td6_filepath = track_path_new
    
    return tracks

def _translate_ride_positions_helper(ride_positions, cy: int, cx: int, cz: int, size_y: int, size_x: int) -> list[tuple[int, int, int]]:
    # Positions vary throughout a search and across episodes. Caching here keeps
    # both the full coordinate key and translated layout alive for every site.
    # Anchor is always the first tile.
    y0, x0, z0 = map(int, ride_positions[0])
    dy, dx, dz = int(cy) - y0, int(cx) - x0, int(cz) - z0

    out = []
    for y, x, z in ride_positions:
        ny, nx, nz = int(y) + dy, int(x) + dx, int(z) + dz
        out.append((ny, nx, nz))

    for (y, x, z) in out:
        if not (0 <= y < size_y) or not (0 <= x < size_x) or z < 0:
            return []

    return out

def _translate_ride_positions(ride_positions, cy: int, cx: int, cz: int, size_y: int, size_x: int, owned_map) -> list[tuple[int, int, int]]:
    """
    Rebase a ride so that the FIRST tile in `ride_positions` lands at (cy, cx, cz).
    Returns a list of integer (y, x, z) tuples.

    - `size_y`, `size_x` are the grid bounds for y/x. z is not bounded here.
    - If `clamp_xy` is False (default), raises ValueError when any translated y/x
    falls outside [0, size_* - 1]. If True, clamps y/x into that range.
    """
    assert len(ride_positions) > 0, "ride_positions must contain at least one (y, x, z) triplet."

    out = _translate_ride_positions_helper(ride_positions, cy, cx, cz, size_y, size_x)
    
    for (y, x, z) in out:
        if not owned_map[y, x]:
            return []
    
    return tuple(out)

def get_positions_for_z(ride_positions, z):
    return tuple([(pos[0], pos[1]) for pos in ride_positions if pos[2] == z])


def _translate_track_positions(track, y, x, z, size_y, size_x, owned_map):
    relative, lower, upper = track.layout
    y, x, z = int(y), int(x), int(z)
    if (y + lower[0] < 0 or y + upper[0] >= size_y
            or x + lower[1] < 0 or x + upper[1] >= size_x or z + lower[2] < 0):
        return []
    translated = relative + (y, x, z)
    if not owned_map[translated[:, 0], translated[:, 1]].all():
        return []
    return [tuple(position) for position in translated.tolist()]


class TrackPlacementSearch:
    """Reuse catalogue-only work across anchors in one unchanged build search."""
    def __init__(self, tracks, size_y, size_x, owned_map):
        self.tracks = tracks
        self.size_y, self.size_x = size_y, size_x
        self.owned_map = owned_map
        self.layouts = [track.layout for track in tracks]
        self.lower = np.asarray([layout[1] for layout in self.layouts], dtype=np.int64).reshape(-1, 3)
        self.upper = np.asarray([layout[2] for layout in self.layouts], dtype=np.int64).reshape(-1, 3)
        # Only station-height tiles are emitted in placement_info. Elevated
        # tiles still participate in bounds and ownership checks below.
        self.ground = [tuple(map(tuple, relative[:-2][relative[:-2, 2] == 0, :2].tolist()))
                       for relative, _, _ in self.layouts]
        unowned = ~owned_map.astype(bool)
        self.unowned_sum = np.pad(unowned.astype(np.int64), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    def get_tracks(self, y, x, z):
        if not self.tracks:
            return []
        cy, cx, cz = int(y), int(x), round(z*1000/8)
        lower, upper = self.lower, self.upper
        indices = np.flatnonzero(
            (cy + lower[:, 0] >= 0) & (cy + upper[:, 0] < self.size_y)
            & (cx + lower[:, 1] >= 0) & (cx + upper[:, 1] < self.size_x)
            & (cz + lower[:, 2] >= 0))
        y0, x0 = cy + lower[indices, 0], cx + lower[indices, 1]
        y1, x1 = cy + upper[indices, 0] + 1, cx + upper[indices, 1] + 1
        summed = self.unowned_sum
        holes = summed[y1, x1] - summed[y0, x1] - summed[y1, x0] + summed[y0, x0]
        good_tracks = []
        for index, unowned in zip(indices, holes):
            relative = self.layouts[index][0]
            # A fully owned bounding box proves ownership. Otherwise retain the
            # exact all-height footprint check, including entrance and exit.
            if unowned and not self.owned_map[relative[:, 0] + cy, relative[:, 1] + cx].all():
                continue
            track = self.tracks[index]
            entrance = (int(relative[-2, 0]) + cy, int(relative[-2, 1]) + cx, z)
            exit_pos = (int(relative[-1, 0]) + cy, int(relative[-1, 1]) + cx, z)
            ride_positions = tuple((py + cy, px + cx) for py, px in self.ground[index])
            assert len(ride_positions) > 0, f"After translating {track.td6_filepath} at {(y,x,z)}, no positions remain"
            delta_x, delta_y = track.e_delta
            placed_track = copy(track)
            placed_track.placement_info = (entrance, exit_pos, ride_positions, (y, x), 0,
                track.td6_filepath, track.entrance.direction, track.exit.direction, (-delta_y, -delta_x))
            good_tracks.append(placed_track)
        return good_tracks


def get_tracks_for_type_for_yxz(ride_data, tracks, y, x, z, size_y, size_x, owned_map, map_dy, map_dx):
    if ride_data.category == 'rollercoaster':
        return TrackPlacementSearch(tracks, size_y, size_x, owned_map).get_tracks(y, x, z)
    good_tracks = []

    for track in tracks:
        track_dir = 0
        track_path = BASE_DIR + '/tracks/' + ride_data.name.split("RIDE_TYPE_")[-1] + '.td6'

        entrance = track.entrance.pt[:2]
        exit_pos = track.exit.pt[:2]
        ride_positions = list(track.coords)

        # update positions by adding y,x
        entrance = (entrance[0] + y, entrance[1] + x)
        exit_pos = (exit_pos[0] + y, exit_pos[1] + x)
        ride_positions = [(pos[0] + y, pos[1] + x) for pos in ride_positions]
        
        ride_pos = (y, x)
        entrance_dir = track.entrance.direction
        exit_dir = track.exit.direction
        delta_x, delta_y = track.e_delta
        delta_x, delta_y = -delta_x, -delta_y # invert the delta to match the entrance direction
        entrance = (entrance[0], entrance[1], z)
        exit_pos = (exit_pos[0], exit_pos[1], z)

        # Catalog tracks are shared across positions and environments. Keep a
        # separate snapshot so another lookup cannot move an already cached ride.
        placed_track = copy(track)
        placed_track.placement_info = (entrance, exit_pos, tuple(ride_positions), ride_pos, track_dir, track_path, entrance_dir, exit_dir, (delta_y, delta_x))
        good_tracks.append(placed_track)
    
    return good_tracks

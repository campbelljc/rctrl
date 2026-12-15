## rctrl

"""Local construction rules for the PathRL OpenRCT2 bridge.

All coordinates and prices here use native integer units (32 XY units per
tile, 8 per height step, 10 money units per GBP). Metadata is exported once;
candidate checks never communicate with the engine.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from paths import SlurmTqdm as tqdm

from gen_envs.affordability_diagnostics import QUOTE_COUNTERS
from gen_envs.openrct2.ride_types import TRACKED_RIDE_TYPES, ALL_SHOP_RIDE_TYPES
from gen_envs.track_support import get_tracks_for_type_for_parksize

CONSTRUCTION_VERSION = 2
MAX_CONSTRUCTION_QUOTES = 4096


def geometry_key(request):
    if request['tracked']:
        return 'track:' + Path(request['path']).name
    return f"ride:{request['ride_type']}:{request['ride_entry_name'] or 'default'}:{request['track_dir']}"


def construction_requests(ride_types, size_y, size_x):
    requests = {}
    for ride in [*ride_types, *ALL_SHOP_RIDE_TYPES]:
        if ride.name in TRACKED_RIDE_TYPES:
            tracks = get_tracks_for_type_for_parksize(ride, size_y, size_x)
            for track in tracks:
                request = dict(tracked=1, path=track.td6_filepath, ride_type=ride.game_ride_type)
                requests[geometry_key(request)] = request
        else:
            for direction in range(4):
                request = dict(tracked=0, ride_type=ride.game_ride_type,
                               ride_entry_name=ride.shop_name or 'default', track_dir=direction)
                requests[geometry_key(request)] = request
    return [dict(key=key, **request) for key, request in sorted(requests.items())]


def construction_fingerprint(park_filename, requests):
    # Content hashes survive copying caches between workers and catch replaced TD6s.
    digest = hashlib.sha256()
    digest.update(f'{CONSTRUCTION_VERSION}:local-base-prices-2'.encode())
    digest.update(Path(park_filename).read_bytes())
    for request in requests:
        digest.update(request['key'].encode())
        if request['tracked']:
            digest.update(Path(request['path']).read_bytes())
    return digest.hexdigest()


def construction_base_prices(data, ride_types, include_supports=True):
    # Estimate supports against level ground at the design origin. This uses
    # static geometry only; actual terrain/clearance/path costs need a build quote.
    # Bare prices exclude these estimates for the planner's budget prefilter.
    def estimate(shape):
        total = 0
        for piece in shape['pieces']:
            supports = 0
            if include_supports:
                for _, _, dz, _, _, _ in piece['blocks']:
                    height = dz // 8 * 8
                    supports += (80 if height < 0 else height) // 16 * piece['support_price']
            total += max(0, piece['price'] + supports)
        return total / 10

    prices = {}
    for ride in tqdm(ride_types, desc='Estimating ride construction costs', leave=False, delay=10):
        if ride.name in TRACKED_RIDE_TYPES:
            prices[ride.game_ride_type] = {
                Path(key[6:]).stem: estimate(shape)
                for key, shape in data['shapes'].items()
                if key.startswith('track:') and 'error' not in shape and shape['ride_type'] == ride.game_ride_type
            }
        else:
            request = dict(tracked=0, ride_type=ride.game_ride_type,
                           ride_entry_name=ride.shop_name or 'default', track_dir=0)
            shape = data['shapes'][geometry_key(request)]
            prices[ride.game_ride_type] = (estimate(shape)
                                          if 'error' not in shape else {})
    return prices


def export_construction_data(bridge, requests):
    # Older bridges silently ignore unknown commands. Use an existing command
    # for capability detection so a missing rebuild fails clearly, not by timeout.
    info = json.loads(bridge.send_action('get_starting_map_info'))
    if info.get('construction_version') != CONSTRUCTION_VERSION:
        raise RuntimeError('OpenRCT2 construction metadata is unavailable; rebuild the PathRL engine')
    data = json.loads(bridge.send_action('get_construction_map'))
    if data.get('version') != CONSTRUCTION_VERSION or data.get('err_no') != 0:
        raise RuntimeError('OpenRCT2 construction metadata is unavailable; rebuild the PathRL engine')
    data['shapes'] = {}
    for start in range(0, len(requests), 32):
        result = json.loads(bridge.send_action('get_construction_geometry', items=requests[start:start+32]))
        if result.get('version') != CONSTRUCTION_VERSION or result.get('err_no') != 0:
            raise RuntimeError(f'Could not export construction geometry: {result}')
        expected = {request['key'] for request in requests[start:start+32]}
        if {shape['key'] for shape in result['shapes']} != expected:
            raise RuntimeError('Incomplete construction geometry export')
        data['shapes'].update({shape['key']: shape for shape in result['shapes']})
    return data


def refresh_starting_map_construction(bridge, park_filename, starting_map, ride_types):
    requests = construction_requests(ride_types, starting_map.size_y, starting_map.size_x)
    fingerprint = construction_fingerprint(park_filename, requests)
    data = starting_map.construction_data
    if data is not None and data.get('version') == CONSTRUCTION_VERSION and data.get('fingerprint') == fingerprint:
        return starting_map
    bridge.send_park(park_filename)
    data = export_construction_data(bridge, requests)
    data['fingerprint'] = fingerprint
    return starting_map._replace(construction_data=data, ride_prices=construction_base_prices(data, ride_types))


class ConstructionError(Exception):
    pass


class ConstructionMap:
    def __init__(self, data, cache_quotes=False):
        if data['version'] != CONSTRUCTION_VERSION:
            raise ValueError('Construction cache version mismatch; regenerate starting-map data')
        self.data = data
        self.cache_quotes = cache_quotes
        self.revision = 0
        self._quotes = {}
        self.diagnostics = dict.fromkeys(QUOTE_COUNTERS, 0)
        self.legacy_construction = bool(data.get('legacy_construction', False))
        self.shapes = data['shapes']
        self.width, self.height = data['width'], data['height']
        self.terrain = np.zeros((self.height, self.width, 4), dtype=np.int32)
        surfaces = np.asarray(data['surfaces'], dtype=np.int32)
        self.terrain[surfaces[:, 1], surfaces[:, 0]] = surfaces[:, 2:]
        self.elements = defaultdict(list)
        for element in data['elements']:
            self.elements[element['x'], element['y']].append(element.copy())

    def invalidate_cache(self):
        # Call this before changing terrain, geometry or rules outside the
        # commit/remove methods. Cash changes do not invalidate construction.
        self.revision += 1
        if self._quotes:
            self.diagnostics['quote_cache_invalidation_events'] += 1
            self.diagnostics['quote_cache_invalidated_entries'] += len(self._quotes)
        self._quotes.clear()

    def cache_token(self):
        return (self.revision, self.legacy_construction,
                *(self.data[name] for name in ('no_money', 'forbid_high', 'forbid_trees',
                    'sandbox', 'disable_clearance', 'disable_support', 'invalid_heights',
                    'path_surface', 'queue_surface', 'railings')),
                tuple(sorted(self.data['additions'].items())))

    def owned(self, x, y, z):
        if not (0 < x < self.width - 1 and 0 < y < self.height - 1):
            return False
        base, _, _, ownership = self.terrain[y, x]
        return self.legacy_construction or self.data['sandbox'] or bool(ownership & 32 or ownership & 16 and (z < base or z >= base + 24))

    def _clear(self, block, reservations, removed, crossing=False):
        x, y, lo, hi, quarters, z_quarters = block
        if not (0 < x < self.width - 1 and 0 < y < self.height - 1):
            raise ConstructionError('Off edge of map')
        if self.data['disable_clearance']:
            return 1, 0
        base, slope, water, _ = map(int, self.terrain[y, x])
        underground = not self.legacy_construction and base >= hi and z_quarters != 15
        underwater = water > lo and base < hi
        if underwater and not self.legacy_construction:
            raise ConstructionError('Cannot build underwater or through the water surface')
        if not self.legacy_construction and self.data['forbid_high'] and hi - base > 144:
            raise ConstructionError('Local authority construction height limit')
        if not self.legacy_construction and not underground and z_quarters != 15:
            # Match ConstructionClearance.cpp, including double-height diagonal slopes.
            for i in range(4):
                bit = 1 << i
                corner = base + (16 if slope & bit else 0)
                if slope == ((15 ^ (1 << ((i + 2) % 4))) | 16):
                    corner += 16
                if quarters & bit and (lo + 32 < corner or not z_quarters & bit and lo < corner):
                    raise ConstructionError('Raise or lower land first')
        price = 0
        for element in self.elements.get((x, y), ()):
            if id(element) in removed:
                continue
            if lo >= element['hi'] or hi <= element['lo'] or not quarters & element['quarters']:
                continue
            if element['type'] == 3 and not (self.data['forbid_trees'] and element.get('tree', False)):
                if not self.data['no_money']:
                    price += element['removal_price']
                continue
            if crossing and slope == 0 and base == lo and element['lo'] == lo:
                if crossing == 'track' and element['type'] == 1 and not element['queue'] and not element['sloped']:
                    continue
                if crossing == 'path' and element['type'] == 2 and element.get('crossing', False):
                    continue
            if not self.legacy_construction:
                raise ConstructionError('Object in the way')
        for other in reservations.get((x, y), ()):
            if not self.legacy_construction and lo < other[3] and hi > other[2] and quarters & other[4]:
                raise ConstructionError('Proposed construction overlaps itself')
        return 2 if underground else 1, price

    def _ride(self, request):
        key = geometry_key(request)
        if key not in self.shapes:
            raise RuntimeError(f'Missing precomputed construction geometry: {key}; regenerate starting-map data')
        shape = self.shapes[key]
        if 'error' in shape:
            raise ConstructionError(shape['error'])
        reservations = defaultdict(list)
        total = 0
        x, y, z = int(request['x']), int(request['y']), int(request['z'])
        for piece in shape['pieces']:
            origin_z = z + piece['origin_z']
            if not self.data['invalid_heights'] and origin_z % 16 != (8 if piece['half_height'] else 0):
                raise ConstructionError('Invalid track height')
            ground = 0
            piece_price = piece['price']
            for dx, dy, dz, clearance, quarters, z_quarters in piece['blocks']:
                bx, by = x + dx, y + dy
                raw_z = z + dz
                lo = raw_z // 8 * 8
                hi = lo + clearance
                if raw_z < 16 or hi > 2032:
                    raise ConstructionError('Track too low or too high')
                # Native ownership checks use the piece origin, not the sequence Z.
                if not self.owned(bx, by, origin_z):
                    raise ConstructionError('Land not owned by park')
                block = (bx, by, lo, hi, quarters, z_quarters)
                flags, cost = self._clear(block, reservations, set(), 'track' if piece['crossing'] else False)
                if ground and ground != flags and not piece['partly_underground']:
                    raise ConstructionError('Cannot build partly above and partly below ground')
                ground = flags
                if piece['above_only'] and flags == 2:
                    raise ConstructionError('Can only build above ground')
                base, slope, water, _ = map(int, self.terrain[by, bx])
                if piece['on_water'] and (not water or water != lo or water - 16 == base and (slope & 15) in (7, 11, 13, 14)):
                    raise ConstructionError('Can only build on water')
                if not self.data['disable_support'] and hi >= base and (hi - base) // 16 > piece['max_support']:
                    raise ConstructionError('Too high for supports')
                support = lo - base
                piece_price += cost + (80 if support < 0 else support) // 16 * piece['support_price']
                reservations[bx, by].append(block)
            total += max(0, piece_price)
        if not request.get('is_shop', False):
            for prefix, clearance in [('entrance', 56), ('exit', 40)]:
                ex, ey, ez = (int(request[prefix + '_' + axis]) for axis in ('x', 'y', 'z'))
                if not self.owned(ex, ey, ez) or ez > 1952:
                    raise ConstructionError('Invalid entrance or exit location')
                block = (ex, ey, ez, ez + clearance, 15, 0)
                _, cost = self._clear(block, reservations, set())
                total += max(0, cost)
                reservations[ex, ey].append(block)
        return total, reservations

    def ride_clearance(self, request):
        try:
            self._ride(request)
            return True
        except ConstructionError:
            return False

    def path_grid(self, x, y, width, height, z):
        if x < 0 or y < 0 or x+width > self.width or y+height > self.height:
            valid = np.zeros((height, width), dtype=bool)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(self.width, x+width), min(self.height, y+height)
            if x1 > x0 and y1 > y0:
                valid[y0-y:y1-y, x0-x:x1-x] = self.path_grid(x0, y0, x1-x0, y1-y0, z)
            return valid
        # A vectorised terrain pass avoids a Python loop over every map tile.
        base = self.terrain[y:y+height, x:x+width, 0]
        slope = self.terrain[y:y+height, x:x+width, 1]
        water = self.terrain[y:y+height, x:x+width, 2]
        ownership = self.terrain[y:y+height, x:x+width, 3]
        owned = ((ownership & 32) != 0) | (((ownership & 16) != 0) & ((z < base) | (z >= base + 24)))
        valid = np.ones(base.shape, dtype=bool) if self.legacy_construction or self.data['sandbox'] else owned
        yy, xx = np.indices(base.shape)
        valid &= (xx+x > 0) & (yy+y > 0) & (xx+x < self.width-1) & (yy+y < self.height-1)
        if self.legacy_construction or self.data['disable_clearance']:
            return valid
        corners = base + 16 * ((slope & 15) != 0) + 16 * ((slope & 16) != 0)
        valid &= (base >= z + 32) | (corners <= z)
        valid &= ~((water > z) & (base < z + 32))
        if self.data['forbid_high']:
            valid &= z + 32 - base <= 144
        for (ex, ey), elements in self.elements.items():
            if not (x <= ex < x+width and y <= ey < y+height) or not valid[ey-y, ex-x]:
                continue
            for element in elements:
                if z < element['hi'] and z+32 > element['lo'] and element['quarters']:
                    if element['type'] != 3 or self.data['forbid_trees'] and element.get('tree', False):
                        valid[ey-y, ex-x] = False
                        break
        return valid

    def _path_clearance(self, path, reservations, removed):
        x, y, z = (int(path[k]) for k in ('x', 'y', 'z'))
        if not self.owned(x, y, z) or not 16 <= z <= 1984:
            raise ConstructionError('Invalid path location')
        queue = bool(path['queue'])
        surface = self.data['queue_surface' if queue else 'path_surface']
        existing = next((e for e in self.elements.get((x, y), ())
                         if e['type'] == 1 and e['lo'] == z and not e['sloped']), None)
        if existing is not None:
            if self.legacy_construction:
                return 0
            return 0 if (existing['queue'] == queue and existing['surface'] == surface
                         and existing['railings'] == self.data['railings']) else 60
        _, cost = self._clear((x, y, z, z+32, 15, 0), reservations, removed, False if queue else 'path')
        if self.legacy_construction:
            return 0
        support = z - int(self.terrain[y, x, 0])
        return cost + 120 + (200 if support < 0 else support // 16 * 50)

    def _scenery_to_clear(self, x, y, removed):
        price = 0
        groups = set()
        for element in self.elements.get((x, y), ()):
            if id(element) in removed or not element.get('clearable', False):
                continue
            group = element.get('group')
            if group is not None:
                if group in groups:
                    continue
                groups.add(group)
            else:
                removed.add(id(element))
            price += element['removal_price']
        if groups:
            for elements in self.elements.values():
                for element in elements:
                    if element.get('group') in groups:
                        removed.add(id(element))
        return price

    def quote(self, request, paths, budget):
        self.diagnostics['quote_calls'] += 1
        if not self.cache_quotes:
            self.diagnostics['quote_cache_misses'] += 1
            return self._quote_uncached(request, paths, budget)
        # A successful build immediately invalidates its quote. Avoid creating
        # keys or retaining prices until a budget failure can benefit from a
        # retry. Previously failed quotes still recheck the current budget.
        key = None
        if self._quotes:
            key = self._quote_key(request, paths)
            cached = self._quotes.get(key)
            if cached is not None:
                self.diagnostics['quote_cache_hits'] += 1
                affordable = self.data['no_money'] or cached <= budget
                return {'err_no': 0 if affordable else 4, 'price': cached,
                        'err_msg': '' if affordable else 'Not enough cash for ride and connecting paths'}
        self.diagnostics['quote_cache_misses'] += 1
        result = self._quote_uncached(request, paths, budget)
        if result['err_no'] == 4:
            if key is None:
                key = self._quote_key(request, paths)
            if len(self._quotes) >= MAX_CONSTRUCTION_QUOTES:
                del self._quotes[next(iter(self._quotes))]
                self.diagnostics['quote_cache_evictions'] += 1
            self._quotes[key] = result['price']
            self.diagnostics['quote_cache_inserts'] += 1
        return result

    def _quote_key(self, request, paths):
        # Retain every field and path order. Dictionary insertion order may
        # cause an extra miss, but cannot make different layouts share a key.
        return (self.cache_token(), tuple(request.items()),
                tuple(tuple(path.items()) for path in paths))

    def _quote_uncached(self, request, paths, budget):
        try:
            total, reservations = self._ride(request)
            removed = set()
            additions = self.data['additions']
            for path in paths:
                # Price in actual execution order, removing shared scenery once.
                total += self._scenery_to_clear(path['x'], path['y'], removed)
                total += self._path_clearance(path, reservations, removed)
                total += (additions['rct2.footpath_item.qtv1'] if path['queue'] else
                          max(additions['rct2.footpath_item.bench1'], additions['rct2.footpath_item.litter1']))
            if self.data['no_money']:
                total = 0
            affordable = self.data['no_money'] or total <= budget
            return {'err_no': 0 if affordable else 4, 'price': int(total),
                    'err_msg': '' if affordable else 'Not enough cash for ride and connecting paths'}
        except ConstructionError as error:
            return {'err_no': 9, 'err_msg': str(error)}

    def commit_ride(self, request, ride_index):
        self.invalidate_cache()
        _, reservations = self._ride(request)
        for (x, y), blocks in reservations.items():
            elements = self.elements[x, y]
            # Native ride placement clears intersecting small scenery.
            if not self.data['disable_clearance']:
                elements[:] = [e for e in elements if not (e['type'] == 3
                    and not (self.data['forbid_trees'] and e.get('tree', False)) and any(
                    b[2] < e['hi'] and b[3] > e['lo'] and b[4] & e['quarters'] for b in blocks))]
            for block in blocks:
                elements.append(dict(x=x, y=y, lo=block[2], hi=block[3], quarters=block[4],
                                     type=2, ride=int(ride_index), clearable=False, removal_price=0))

    def commit_path(self, x, y, z, queue):
        self.invalidate_cache()
        removed = set()
        self._scenery_to_clear(x, y, removed)
        if removed:
            for elements in self.elements.values():
                elements[:] = [e for e in elements if id(e) not in removed]
        self.remove_path(x, y, z)
        self.elements[x, y].append(dict(x=x, y=y, lo=z, hi=z+32, quarters=15, type=1,
            ride=-1, queue=bool(queue), sloped=False, clearable=False, removal_price=0,
            surface=self.data['queue_surface' if queue else 'path_surface'], railings=self.data['railings']))

    def remove_path(self, x, y, z):
        self.invalidate_cache()
        elements = self.elements.get((x, y), [])
        elements[:] = [e for e in elements if not (e['type'] == 1 and e['lo'] == z)]

    def remove_ride(self, ride_index):
        self.invalidate_cache()
        for elements in self.elements.values():
            elements[:] = [e for e in elements if e['ride'] != ride_index]
